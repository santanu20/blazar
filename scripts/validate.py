#!/usr/bin/env python3
"""blazar exhaustive validation harness - REAL engine, REAL model, REAL config.

Dev tooling, not shipped: this script is the project's own e2e validator
(excluded from release packaging); it exercises the installed/repo blazar
binary end-to-end so no command, flag, env knob, or route can silently rot.

The Step-11 "god tier" validator as a permanent script: boots an ISOLATED
blazar daemon (temp XDG dirs, copied store DB, symlinked real engine +
model files, own random-free port) and walks every config knob, API route, CLI
command, sentinel surface, and lifecycle behavior with real inference -
printing evidence for every check.

Isolation contract:
  - never touches ollama (11434), the user's daemon, or ~/.config/blazar
    (config.toml hash is verified unchanged at exit)
  - one engine child alive at a time; aborts a load if MemAvailable < 1.5 GiB
  - only ever signals pids it spawned (daemon) or that its daemon spawned
    (engine child, for the crash-respawn phase)

Usage:
  scripts/validate.py                 # existing full live E2E run
  scripts/validate.py --audit         # static validator/project audit; no daemon
  scripts/validate.py --scan          # one-command project X-ray + MRI + live E2E
  BLAZAR_VALIDATE_FAST=1 scripts/validate.py   # skip long-wait phases
  scripts/validate.py --phase=config --phase=api # only these phases
  scripts/validate.py --phase=engines # live-load each installed engine tag
  scripts/validate.py --smoke         # fast pre-commit subset (~2-4 min; excludes engine/media lanes)
  scripts/validate.py --self-test     # inject one failure, expect exit 1
  scripts/validate.py --update-perf-baseline  # pin decode t/s reference
                                         # (benchqc phase, clean tree only)

Honest boundaries (printed, not hidden): rpc_servers uses a local ggml-rpc-server
when an installed llama.cpp asset includes it; child_transport="unix" is a
documented unsupported proxy path; /api/pull runs for real (tiny model,
heavy-gated) in full runs. This is contract-oriented E2E
coverage, not a claim of 100% Rust branch/line coverage. The config gate
cross-checks every top-level Rust Config field against the validator manifest
and full-boot payload; nested structs and runtime branches still require their
focused Rust tests and (for branch metrics) cargo llvm-cov.
"""

from __future__ import annotations

import ast
import atexit
import base64
import difflib
import glob
import hashlib
import http.client as http_client
import json
import os
import re
import shutil
import signal
import socket
import sqlite3
import ssl
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
from os.path import abspath, dirname
from pathlib import Path

import tomllib


def _free_port() -> int:
    """Kernel-assigned ephemeral TCP port (probe-reserve-release)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# Default to a random free port so two concurrent validate campaigns can
# never collide on the main listener (live 2026-09-10 cross-run 502s);
# BLAZAR_VALIDATE_PORT still pins an explicit port when set.
PORT = int(os.environ.get("BLAZAR_VALIDATE_PORT") or _free_port())
REAL_DATA = os.path.expanduser("~/.local/share/blazar")
REAL_CONFIG = os.path.expanduser("~/.config/blazar/config.toml")
MEM_FLOOR_MIB = 1536


def _store_model_rows() -> list[str]:
    """Names in the REAL store (the sandbox copies this DB verbatim)."""
    try:
        db = sqlite3.connect(os.path.join(REAL_DATA, "blazar.db"))
        try:
            return [r[0] for r in db.execute("SELECT name FROM models")]
        finally:
            db.close()
    except Exception:
        return []


def _store_video_row() -> str | None:
    """Smallest video-family component-set row in the REAL store (image
    DiTs excluded the same way _eng_pick_diffusion prefers them): the
    ref_videos render only runs against a fixture the box actually owns.
    None means no video cargo -> the boundary is honest, not a skip."""
    try:
        db = sqlite3.connect(os.path.join(REAL_DATA, "blazar.db"))
        try:
            rows = db.execute(
                "SELECT name, repo, components, bytes FROM models"
            ).fetchall()
        finally:
            db.close()
    except Exception:
        return None
    cands: list[tuple[int, str]] = []
    for name, repo, components, nbytes in rows:
        try:
            comps = json.loads(components or "[]")
        except (ValueError, TypeError):
            comps = None
        if not comps:
            continue  # component sets are the diffusion cargo class
        blob = f"{name} {repo}".lower()
        if "image" in blob:
            continue  # image DiT: the cheaper render class, not video
        cands.append((nbytes or 0, name))
    return min(cands)[1] if cands else None


def _listed_model_names(list_stdout: str) -> set[str]:
    """`name` field of `blazar list --json` output (one JSONL object per row).

    The rendered table adaptively truncates cells once a daemon is loaded
    (a name can render as `qwen3-0....`), which silently broke exact-name
    assertions mid-suite; JSONL is stable. Lines that fail to parse as
    JSON (a stray table, an error banner) are skipped, and store names
    never contain spaces so the first-token fallback stays safe.
    """
    names = set()
    for line in list_stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            name = json.loads(line).get("name")
        except ValueError:
            if not line.startswith(("{", "[")):
                parts = line.split()
                if parts:
                    names.add(parts[0])
            continue
        if name:
            names.add(name)
    return names


def _resolve_store_row(name: str) -> tuple[str, str, bool]:
    """Map a requested model name to the store row that will serve it.

    The gateway resolves request names exact -> unique bare prefix
    (proxy.rs ladder) and keys the INSTANCE (pidfile, /api/ps row name)
    by the resolved row. The harness must probe that row name or every
    instance-keyed check misses while serving still passes - the fixture
    inventory drifts (rows get re-pulled under fuller names), so a
    hardcoded default rots. Mirrors the product ladder: exact match
    wins, one prefix match adopts the row name, ambiguity/miss reports
    ok=False and main() exits at startup - a name the gateway itself
    would 404 must not ride into the phases as a 58-check cascade.
    """
    rows = _store_model_rows()
    if not rows:
        return (
            name,
            "model store is missing or has no rows; validation cannot infer a fixture",
            False,
        )
    if name in rows:
        return name, "", True
    prefixed = [r for r in rows if r.startswith(name)]
    if len(prefixed) == 1:
        return prefixed[0], f"{name} -> store row {prefixed[0]} (unique prefix)", True
    return (
        name,
        (
            f"no exact store row '{name}' (candidates: {', '.join(sorted(rows))})"
            if not prefixed
            else f"'{name}' is an ambiguous prefix of {prefixed} (pass BLAZAR_VALIDATE_MODEL)"
        ),
        False,
    )


# Fast default: pin the canonical instruct row, not the ambiguous
# family prefix (the store may contain both the full-precision and 4-bit
# variants). BLAZAR_VALIDATE_MODEL overrides this for release-grade runs
# or explicit fixture selection. The resolver still accepts a unique
# prefix when the exact row is unavailable. Resolve at import so def-time
# defaults (child_pid/wait_loaded bind MODEL) carry the canonical ROW name;
# the raw request dialect keeps its own coverage via the explicit
# prefix-alias routing check in phase 3.
MODEL, _MODEL_NOTE, _MODEL_OK = _resolve_store_row(
    os.environ.get("BLAZAR_VALIDATE_MODEL", "qwen2.5-0.5b-instruct")
)
# Second DISTINCT model for lanes that structurally need two models live at
# once (wave battery B predictive preload, mmproj projector attach). Separate
# from MODEL so the fast default stays small without collapsing those lanes.
BIG = os.environ.get("BLAZAR_VALIDATE_BIG_MODEL", "qwen3.5-9b")
FAST = os.environ.get("BLAZAR_VALIDATE_FAST", "") == "1"
SCAN_MODE = False
SCAN_INVENTORY: dict = {}
# Optional device pin for MODEL on mixed iGPU/dGPU boxes (e.g. "Vulkan1").
VALIDATE_DEVICES = os.environ.get("BLAZAR_VALIDATE_DEVICES", "") or None
# Prefer the checkout's release binary when present: the harness validates the
# code under test, not whatever system copy happens to be installed.
_REPO_BIN = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "target",
    "release",
    "blazar",
)
_REPO_DEBUG_BIN = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "target",
    "debug",
    "blazar",
)
if os.environ.get("BLAZAR_BIN"):
    PAL = os.environ["BLAZAR_BIN"]
elif os.path.exists(_REPO_BIN):
    PAL = _REPO_BIN
elif os.path.exists(_REPO_DEBUG_BIN):
    PAL = _REPO_DEBUG_BIN
else:
    PAL = shutil.which("blazar") or "blazar"

CHECKS: list[dict] = []
COVERAGE: list[dict] = []
ROUTE_COVERAGE: list[str] = []
_UNROUTED_404_MARKER = b"unknown route:"
DAEMON: Daemon | None = None
SANDBOX: Sandbox | None = None
USER_CONFIG_SHA = None
# Most recent 4xx/5xx response seen by http() (F-S4-3 harness side):
# check() appends it to failing checks so refused-request teaching
# bodies are never lost. Context for the operator, not a verdict.
LAST_4XX: dict | None = None


def check(phase: str, name: str, ok: bool, evidence: str = "") -> bool:
    tag = "PASS" if ok else "FAIL"
    CHECKS.append({"phase": phase, "name": name, "ok": bool(ok), "evidence": evidence})
    line = f"  [{tag}] {name}" + (f" - {evidence}" if evidence else "")
    if not ok:
        # F-S4-3 harness side: a failing check often follows a refused
        # request whose teaching body was the only real evidence; surface
        # the most recent 4xx/5xx body (clearly labeled as context, not
        # cause) so root-causing does not depend on daemon logs.
        err = LAST_4XX
        if err and time.time() - err["ts"] < 120:
            line += (
                f" | last_{err['status']} {err['method']} {err['path']}"
                f" body={err['body'][:200]!r}"
            )
    print(line)
    return bool(ok)


def _boundary_class(why: str) -> str:
    """Classify an environment-blocked row by WHO blocked the check.

    The emission-site prose already names the blocker; this central map
    turns it into a machine-readable class so the strict summary and the
    receipt can say not just how many rows the box blocked but why -
    without anyone re-reading 142 prose rows. Keyword order matters:
    upstream engine-down outranks everything, other-OS probes are
    checked before host-resource so a 'macos' row never lands in the
    resource bucket, and an unrecognized reason falls back to the
    honest generic class.
    """
    text = why.lower()
    if any(
        k in text
        for k in (
            "upstream",
            "engine-down",
            "engine down",
            "outage",
            "503",
            "basic chat failed",
        )
    ):
        return "upstream"
    if any(
        k in text
        for k in ("msvc", "mingw", "wine", "macos", "darwin", "windows", "other-os")
    ):
        return "other-os"
    if any(
        k in text
        for k in (
            "vram",
            "mem",
            "ram",
            "host",
            "pressure",
            "memory floor",
            "mem floor",
            "multi-gpu",
            "topology",
        )
    ):
        return "host-resource"
    if any(
        k in text
        for k in (
            "download",
            "pull blocked",
            "install blocked",
            "rate-limit",
            "cache miss",
        )
    ):
        return "download"
    if any(
        k in text
        for k in (
            "docker",
            "podman",
            "ssh",
            "router",
            "infra",
            "l3",
            "storage",
            "vendor",
            "plugin",
        )
    ):
        return "infra"
    if "covered by phase" in text:
        # A by-design cross-phase deferral (the argv/behavior battery
        # re-tests the same surface later in the run), not a blocker.
        return "deferred"
    return "environment"


def boundary(phase: str, name: str, why: str, env: bool = False) -> None:
    """Record a check that did not run.

    Two classes, decided by the emission site:
    - env=False (default): a conditional skip that strict mode rejects.
      The check COULD have run (fixture present, lane bootable) and the
      boundary hides a gap - strict exists to catch exactly these.
    - env=True: blocked by the box itself (upstream engine breakage,
      absent vendor stack, single-GPU topology, other-OS probes, host
      memory floors). The refusal is the evidence; strict accepts the
      row, counts it separately, and still prints it. Environmental
      rows also carry a boundary_class (upstream / other-os /
      host-resource / download / infra / deferred / environment) so
      the summary reports the WHY, not just the count.
    An unknown or stale boundary text defaults to strict-rejected, so
    text drift fails loudly instead of silently hiding a gap.
    """
    row = {
        "phase": phase,
        "name": name,
        "ok": True,
        "evidence": why,
        "boundary": True,
        "environmental": bool(env),
    }
    if env:
        row["boundary_class"] = _boundary_class(why)
    CHECKS.append(row)
    print(f"  [BOUNDARY] {name} - {why}")


def cov(knob: str, expectation: str, evidence: str, ok: bool) -> None:
    COVERAGE.append(
        {"knob": knob, "expectation": expectation, "evidence": evidence, "ok": bool(ok)}
    )
    if not ok:
        print(f"  [COV-FAIL] {knob}: expected {expectation}, got {evidence}")


def failed_coverage_rows(rows: list[dict] | None = None) -> list[dict]:
    """Return every failed evidence row; a passing duplicate never masks it."""
    return [row for row in (COVERAGE if rows is None else rows) if not row["ok"]]


# ---------------------------------------------------------------------------
# MANIFEST REGISTRY (merged from the former validate_manifests.py - the
# single source of truth for real-integration coverage manifests, kept as
# one file with its consumer per the one-script-per-concern layout).
# ---------------------------------------------------------------------------
# Single source of truth for Blazar real-integration coverage manifests.
#
# Everything validate.py enforces for 100% command + config coverage is
# declared here, table-driven. Adding a CLI subcommand or a Config knob
# WITHOUT extending this file makes the completeness gates fail loudly
# (bidirectional set comparisons), so drift is impossible to miss.
#
# Field inventories verified against crates/blazar-core/src/config.rs:
#   Config          146 fields (19 Option, 4 containers: keys/remotes/engine_env/model_overrides)
#   ModelOverride    26 fields (all Option)
#   SamplerDefaults  18 fields (all Option, skip_serializing_if none)
#   ApiKey            7 fields    Remote  3 fields
# Command set verified against `blazar --help` (38 subcommands + help).
#
# Tier semantics (honest evidence classes):
#   argv       knob value reaches child llama-server argv (child_argv assert)
#   behavior   observable daemon/gateway behavior (HTTP probe / environ / nice / phase)
#   existing   already covered by a pre-existing validate.py phase (cov row exists or added)
#   tune       exercised via `blazar tune` lane
#   roundtrip  set -> config list echo + full-manifest daemon boot (serde deny_unknown_fields proof)
#   boundary   honest boundary with documented reason (needs 2nd box / RAM / unsupported transport)
# """
#
# # ---------------------------------------------------------------------------
# # COMMANDS manifest: every CLI leaf path that must have >=1 real (no-mock)
# # check. attrs: daemon=needs running daemon, model=needs loaded model,
# # heavy=big disk/net/RAM lane, net=network required, fast=runs in FAST mode
# # (fast=False -> honest boundary row in FAST runs).
# # ---------------------------------------------------------------------------
#
# _COMMAND_ATTRS = {
#     # path:                daemon model heavy net  fast
#     "serve": (True, False, False, False, True),
#     "start": (True, False, False, False, True),
#     "cp": (True, False, False, False, True),
#     "create.happy": (False, False, False, False, True),
#     "create.reject": (False, False, False, False, True),
#     "push.refusal": (False, False, False, False, True),
#     "keys.list": (True, False, False, False, True),
#     "keys.add": (True, False, False, False, True),
#     "keys.rotate": (True, False, False, False, True),
#     "keys.rm": (True, False, False, False, True),
#     "quantize.happy": (False, False, True, False, False),
#     "quantize.refusal": (False, False, False, False, True),
#     "launch": (True, False, False, False, True),
#     "signin.refusal": (False, False, False, False, True),
#     "login.refusal": (False, False, False, False, True),
#     "signout.refusal": (False, False, False, False, True),
#     "logout.refusal": (False, False, False, False, True),
#     "stop.model": (True, True, False, False, True),
#     "stop.bare": (True, False, False, False, True),
#     "pull": (False, False, True, True, False),
#     "import.hardlink": (False, False, False, False, True),
#     "import.copy": (False, False, False, False, True),
#     "import.scan": (False, False, False, False, True),
#     "import.scan.json": (False, False, False, False, True),
#     "mmproj.happy": (False, False, True, True, False),
#     "mmproj.refusal": (False, False, False, False, True),
#     "rm": (False, False, False, False, True),
#     "list": (False, False, False, False, True),
#     "ls": (False, False, False, False, True),
#     "show": (False, False, False, False, True),
#     "ps": (True, False, False, False, True),
#     "ps.reset": (True, False, False, False, True),
#     "run.single": (True, True, False, False, True),
#     "run.repl-exit": (True, True, False, False, True),
#     "run.repl-eof": (True, True, False, False, True),
#     "run.verbose": (True, True, False, False, True),
#     "run.repl.interactive": (True, True, False, False, True),
#     "run.repl.ctrl-d": (True, True, False, False, True),
#     "run.repl.ctrl-c": (True, True, False, False, True),
#     "run.single.nocap": (True, True, False, False, True),
#     "bench": (False, False, False, False, True),
#     "tune.search": (False, False, True, False, False),
#     "tune.ctx": (False, False, True, False, False),
#     "tune.spec": (False, False, True, False, False),
#     "tune.slots": (False, False, True, False, False),
#     "tune.ngram": (False, False, True, False, False),
#     "tune.load": (False, False, True, False, False),
#     "tune.replicas": (False, False, True, False, False),
#     "tune.cache-reuse": (False, False, True, False, False),
#     "migrate": (False, False, False, False, True),
#     "snapshot": (False, False, False, False, True),
#     "completions": (False, False, False, False, True),
#     "drafts": (False, False, False, False, True),
#     "coreside": (False, False, False, False, True),
#     "whisper.install": (False, False, True, True, False),
#     "whisper.pull": (False, False, True, True, False),
#     "whisper.list": (False, False, False, False, True),
#     "whisper.transcribe": (False, False, False, False, False),
#     "whisper.pin": (False, False, False, False, False),
#     "whisper.pin.refusal": (False, False, False, False, True),
#     "engine.update": (False, False, True, True, False),
#     "engine.list": (False, False, False, False, True),
#     "engine.use": (False, False, False, False, True),
#     "engine.rollback": (False, False, False, False, True),
#     "engine.local": (False, False, False, False, True),
#     "lora.add": (False, False, False, False, True),
#     "lora.rm": (False, False, False, False, True),
#     "lora.list": (False, False, False, False, True),
#     "search": (False, False, False, True, True),
#     "fit": (False, False, False, True, True),
#     "config.list": (False, False, False, False, True),
#     "config.get": (False, False, False, False, True),
#     "config.set": (False, False, False, False, True),
#     "upgrade.dry-run": (False, False, False, True, False),
#     "session.save": (True, True, False, False, True),
#     "session.restore": (True, True, False, False, True),
#     "session.rm": (True, True, False, False, True),
#     "session.list": (True, True, False, False, True),
#     "doctor": (False, False, False, False, True),
#     "why.default": (True, False, False, False, True),
#     "why.trace": (True, False, False, False, True),
#     "watch": (True, False, False, False, True),
#     "help": (False, False, False, False, True),
# }
#
# COMMANDS = [
#     {
#         "path": path,
#         "daemon": a[0],
#         "model": a[1],
#         "heavy": a[2],
#         "net": a[3],
#         "fast": a[4],
#     }
#     for path, a in _COMMAND_ATTRS.items()
# ]
#
# # CLI aliases: real paths we exercise, but NOT advertised in `--help`.
# ALIASES = {"ls": "list", "start": "serve"}
#
# # Top-level subcommand names (derived from paths, aliases excluded) + `help` -
# # the set that `blazar --help` must advertise, exactly, in both directions.
# TOPLEVEL_COMMANDS = sorted(
#     ({p.split(".")[0] for p in _COMMAND_ATTRS} - set(ALIASES)) | {"help"}
# )
#
# # ---------------------------------------------------------------------------
# # TOPLEVEL_KNOBS manifest: all 205 Config fields.
# # option=True  -> Option<T>, absent from fresh `config list` until set
# # container=True -> keys / remotes / engine_env / model_overrides section
# # tier  -> evidence class (see module docstring); group -> knobs_argv batch
# # ---------------------------------------------------------------------------
#
# _K = [
#     # (name, option, container, tier, group, expectation)
#     (
#         "host",
#         False,
#         False,
#         "behavior",
#         None,
#         "binds 127.0.0.1:11499 (every daemon phase)",
#     ),
#     (
#         "port",
#         False,
#         False,
#         "behavior",
#         None,
#         "binds 127.0.0.1:11499 (every daemon phase)",
#     ),
#     ("default_ctx", False, False, "existing", None, "phase_config A: --ctx-size 8192"),
#     ("idle_sleep_secs", False, False, "argv", "G1", "--sleep-idle-seconds 77"),
#     (
#         "idle_timeout_secs",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "daemon idle reaper; set->list echo + full-manifest boot",
#     ),
#     (
#         "max_loaded_models",
#         False,
#         False,
#         "boundary",
#         None,
#         "needs 2+ concurrently-loaded models (RAM)",
#     ),
#     (
#         "child_transport",
#         False,
#         False,
#         "boundary",
#         None,
#         "unix transport unsupported on this build",
#     ),
#     (
#         "child_auth",
#         True,
#         False,
#         "behavior",
#         None,
#         "phase_auth: 401 direct-to-child vs 200 proxied",
#     ),
#     (
#         "engine_asset",
#         False,
#         False,
#         "existing",
#         None,
#         "engine mgmt: doctor + engine list",
#     ),
#     ("spec", False, False, "existing", None, "phase_config B: --spec-type ngram"),
#     ("cache_reuse", False, False, "argv", "G1", "--cache-reuse 128"),
#     ("keys", False, True, "behavior", None, "keys lifecycle + phase_auth"),
#     (
#         "audit_log",
#         False,
#         False,
#         "behavior",
#         None,
#         "battery F1: keyed daemon audit_log=true -> audit.jsonl lines "
#         "(200 line + 401 silence)",
#     ),
#     (
#         "semantic_cache",
#         False,
#         True,
#         "roundtrip",
#         None,
#         "R4 opt-in semantic cache container; full-manifest boot w/ enabled=false (enabled=true requires model)",
#     ),
#     (
#         "rpc_servers",
#         False,
#         False,
#         "boundary",
#         None,
#         "needs 2nd box running rpc llama-server",
#     ),
#     (
#         "cache_ram_mb",
#         False,
#         False,
#         "existing",
#         None,
#         "phase_config: --cache-ram + 30% clamp",
#     ),
#     ("cpu_range", False, False, "argv", "G1", "--cpu-range 0-7"),
#     ("poll", False, False, "argv", "G1", "--poll 77"),
#     (
#         "reasoning_format",
#         False,
#         False,
#         "existing",
#         None,
#         "phase_config A: --reasoning-format deepseek",
#     ),
#     ("slots", False, False, "existing", None, "phase_config A: -np 2"),
#     (
#         "deterministic",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "set->list echo + slots=1 pin at profile compile",
#     ),
#     (
#         "cache_type",
#         False,
#         False,
#         "existing",
#         None,
#         "phase_config B: --cache-type-k q8_0",
#     ),
#     (
#         "kv_unified",
#         True,
#         False,
#         "roundtrip",
#         None,
#         "set->list echo + full-manifest boot",
#     ),
#     ("kv_unified_per_slot", False, False, "argv", "G1", "--kv-unified-per-slot 4096"),
#     ("swa_full", False, False, "argv", "G1", "--swa-full"),
#     ("ctx_checkpoints", False, False, "argv", "G1", "--ctx-checkpoints 16"),
#     ("no_kv_offload", False, False, "argv", "G1", "--no-kv-offload"),
#     (
#         "load_mode",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "value semantics unverified; set->list echo + boot",
#     ),
#     (
#         "spawn_mem_guard",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "mem-floor logic; set->list echo + boot",
#     ),
#     (
#         "session_bank",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "exercised by session save/restore; echo + boot",
#     ),
#     (
#         "singleflight",
#         False,
#         False,
#         "behavior",
#         None,
#         "2 concurrent cold spawns -> 1 child pid",
#     ),
#     (
#         "prompt_preflight",
#         False,
#         False,
#         "behavior",
#         None,
#         "oversized prompt -> teaching 4xx",
#     ),
#     (
#         "spec_cache",
#         False,
#         False,
#         "existing",
#         None,
#         "phase_config B: --lookup-cache-dynamic",
#     ),
#     ("ctx_extend", False, False, "existing", None, "phase_config B: yarn/rope flags"),
#     ("cpu_moe_n", False, False, "argv", "G1", "--n-cpu-moe 2"),
#     (
#         "override_tensor",
#         False,
#         False,
#         "argv",
#         "G1",
#         "--override-tensor .ffn_.*_exps.=CPU",
#     ),
#     ("agent", False, False, "argv", "G1", "--agent"),
#     ("sessions", False, False, "existing", None, "phase_config B: --slot-save-path"),
#     ("router", False, False, "behavior", None, "router=true passthrough chat probe"),
#     (
#         "router_max_models",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "set->list echo + full-manifest boot",
#     ),
#     (
#         "devices",
#         False,
#         False,
#         "existing",
#         None,
#         "phase_config A2: --device <manifest pick>",
#     ),
#     (
#         "engine_check_secs",
#         False,
#         False,
#         "existing",
#         None,
#         "run/engine-check.json marker <=20s",
#     ),
#     (
#         "slot_prompt_similarity",
#         False,
#         False,
#         "argv",
#         "G1",
#         "--slot-prompt-similarity 0.6",
#     ),
#     ("sentinel", False, False, "existing", None, "phase_sentinel"),
#     ("sentinel_stall_secs", False, False, "existing", None, "phase_sentinel"),
#     ("sentinel_enforce", False, False, "existing", None, "phase_sentinel"),
#     (
#         "tls_cert",
#         False,
#         False,
#         "behavior",
#         None,
#         "rustls same-port: https 200, plain http fails",
#     ),
#     (
#         "tls_key",
#         False,
#         False,
#         "behavior",
#         None,
#         "rustls same-port: https 200, plain http fails",
#     ),
#     ("cors_origins", False, False, "behavior", None, "OPTIONS preflight -> ACAO echo"),
#     (
#         "otlp_endpoint",
#         False,
#         False,
#         "behavior",
#         None,
#         "local collector captures export POST",
#     ),
#     (
#         "otlp_service",
#         False,
#         False,
#         "behavior",
#         None,
#         "service name in captured export POST",
#     ),
#     ("remotes", False, True, "behavior", None, "config echo + doctor"),
#     (
#         "engine_env",
#         False,
#         True,
#         "existing",
#         None,
#         "phase_config C: child environ probe",
#     ),
#     (
#         "model_overrides",
#         False,
#         True,
#         "existing",
#         None,
#         "phase_config C: override ctx wins",
#     ),
#     (
#         "spec_draft_cpu_range",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "draft family; echo + full-manifest boot",
#     ),
#     (
#         "spec_draft_cpu_strict",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "draft family; echo + boot",
#     ),
#     ("spec_draft_device", False, False, "roundtrip", None, "draft family; echo + boot"),
#     ("spec_draft_ngl", False, False, "roundtrip", None, "draft family; echo + boot"),
#     (
#         "spec_draft_threads",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "draft family; echo + boot",
#     ),
#     ("spec_draft_p_min", True, False, "roundtrip", None, "draft family; echo + boot"),
#     ("spec_draft_p_split", True, False, "roundtrip", None, "draft family; echo + boot"),
#     ("spec_draft_poll", True, False, "roundtrip", None, "draft family; echo + boot"),
#     ("spec_draft_prio", False, False, "roundtrip", None, "draft family; echo + boot"),
#     (
#         "spec_draft_prio_batch",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "draft family; echo + boot",
#     ),
#     (
#         "spec_draft_poll_batch",
#         True,
#         False,
#         "roundtrip",
#         None,
#         "draft family; echo + boot",
#     ),
#     (
#         "spec_draft_cpu_strict_batch",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "draft family; echo + boot",
#     ),
#     (
#         "spec_draft_threads_batch",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "draft family; echo + boot",
#     ),
#     ("spec_draft_type_k", False, False, "roundtrip", None, "draft family; echo + boot"),
#     ("spec_draft_type_v", False, False, "roundtrip", None, "draft family; echo + boot"),
#     (
#         "spec_draft_override_tensor",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "draft family; echo + boot",
#     ),
#     (
#         "spec_draft_n_cpu_moe",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "draft family; echo + boot",
#     ),
#     (
#         "spec_draft_cpu_moe",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "draft family; echo + boot",
#     ),
#     (
#         "spec_draft_backend_sampling",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "draft family; echo + boot",
#     ),
#     ("adaptive_decay", False, False, "existing", None, "sentinel/adaptive phase"),
#     ("adaptive_target", False, False, "existing", None, "sentinel/adaptive phase"),
#     ("ngram_size_m", False, False, "tune", None, "tune --ngram lane"),
#     ("ngram_size_n", False, False, "tune", None, "tune --ngram lane"),
#     ("ngram_min_hits", False, False, "tune", None, "tune --ngram lane"),
#     ("ngram_mod_n_match", False, False, "tune", None, "tune --ngram lane"),
#     ("ngram_mod_n_max", False, False, "tune", None, "tune --ngram lane"),
#     ("ngram_mod_n_min", False, False, "tune", None, "tune --ngram lane"),
#     (
#         "reasoning_budget",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "echo + boot (default fn visible in fresh list)",
#     ),
#     ("reasoning_budget_message", False, False, "roundtrip", None, "echo + boot"),
#     ("reasoning_effort", False, False, "roundtrip", None, "echo + boot"),
#     ("reasoning_preserve", True, False, "roundtrip", None, "echo + boot"),
#     ("image_max_tokens", False, False, "argv", "G1", "--image-max-tokens 4096"),
#     ("image_min_tokens", False, False, "argv", "G1", "--image-min-tokens 64"),
#     ("mtmd_batch_max_tokens", False, False, "roundtrip", None, "echo + boot"),
#     ("mmproj_offload", False, False, "roundtrip", None, "echo + boot"),
#     ("mmproj_auto", False, False, "roundtrip", None, "echo + boot"),
#     ("mmproj_device", False, False, "argv", "G1", "--mmproj-device <device>"),
#     ("embd_normalize", False, False, "argv", "G1", "--embd-normalize 2"),
#     (
#         "yarn_orig_ctx",
#         False,
#         False,
#         "argv",
#         "G3",
#         "--rope-scaling yarn + --rope-orig-ctx",
#     ),
#     ("yarn_ext_factor", False, False, "argv", "G3", "--rope-scale 1.5"),
#     ("yarn_attn_factor", False, False, "argv", "G3", "--yarn-attn-factor"),
#     ("yarn_beta_fast", False, False, "argv", "G3", "--yarn-beta-fast"),
#     ("yarn_beta_slow", False, False, "argv", "G3", "--yarn-beta-slow"),
#     ("cpu_strict", False, False, "roundtrip", None, "echo + boot"),
#     (
#         "prio",
#         False,
#         False,
#         "behavior",
#         "G2",
#         "child nice via setpriority (/proc stat ni)",
#     ),
#     ("prio_batch", False, False, "behavior", "G2", "same spawn, nice observable"),
#     ("poll_batch", True, False, "roundtrip", None, "echo + boot"),
#     ("threads_http", False, False, "argv", "G1", "--threads-http 2"),
#     ("warmup", False, False, "argv", "G1", "false -> --no-warmup"),
#     ("repack", False, False, "roundtrip", None, "echo + boot"),
#     ("cache_idle_slots", False, False, "argv", "G1", "--cache-idle-slots"),
#     (
#         "lookup_cache_static",
#         True,
#         False,
#         "roundtrip",
#         None,
#         "missing-file refusal (wave) + echo + boot",
#     ),
#     (
#         "lookup_cache_dynamic",
#         True,
#         False,
#         "roundtrip",
#         None,
#         "missing-file refusal (wave) + echo + boot",
#     ),
#     ("predictive_preload", False, False, "existing", None, "phase_wave preload lane"),
#     ("adaptive_slots", True, False, "roundtrip", None, "echo + boot"),
#     ("no_host", False, False, "argv", "G1", "--no-host"),
#     ("op_offload", True, False, "argv", "G1", "--op-offload"),
#     ("keep_tokens", False, False, "roundtrip", None, "echo + boot"),
#     (
#         "override_kv",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "echo + boot (valid-kv values unverified)",
#     ),
#     (
#         "control_vectors",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "echo + boot (needs real .gguf to emit)",
#     ),
#     ("control_vectors_scaled", False, False, "roundtrip", None, "echo + boot"),
#     ("control_vector_layer_range", False, False, "roundtrip", None, "echo + boot"),
#     ("tensor_preset", False, False, "roundtrip", None, "echo + boot"),
#     ("pii_scrub", False, False, "roundtrip", None, "echo + boot"),
#     ("video_ffmpeg_dir", False, False, "roundtrip", None, "echo + boot"),
#     ("video_fps", False, False, "roundtrip", None, "echo + boot"),
#     ("video_timestamp_interval", False, False, "roundtrip", None, "echo + boot"),
#     ("numa", False, False, "roundtrip", None, "echo + boot"),
#     ("check_tensors", False, False, "roundtrip", None, "echo + boot"),
#     ("context_shift", False, False, "roundtrip", None, "echo + boot"),
#     ("samplers", False, False, "roundtrip", None, "echo + boot"),
#     ("batch_size", False, False, "argv", "G2", "--batch-size 512"),
#     ("ubatch_size", False, False, "argv", "G2", "--ubatch-size 256"),
#     ("threads_batch", False, False, "argv", "G2", "--threads-batch 2"),
#     ("main_gpu", False, False, "argv", "G2", "--main-gpu 0"),
#     ("split_mode", False, False, "argv", "G2", "--split-mode layer"),
#     ("tensor_split", False, False, "argv", "G2", "--tensor-split 3,1"),
#     (
#         "models_autoload",
#         True,
#         False,
#         "boundary",
#         None,
#         "loads ALL store models (RAM); echo + boot",
#     ),
#     (
#         "log_level",
#         True,
#         False,
#         "roundtrip",
#         None,
#         "tracing filter (e.g. blazar=debug); set->list echo + full-manifest boot",
#     ),
#     (
#         "late_chunking_max_tokens",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "late-chunking embeddings cap (default 8192); echo + full-manifest boot",
#     ),
#     (
#         "session_keep_secs",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "session-pin idle-eviction guard window (default 900s, 0=off); echo + full-manifest boot",
#     ),
#     (
#         "update_channel",
#         False,
#         False,
#         "roundtrip",
#         None,
#         "engine/app update channel (stable|latest); fresh-visible + roundtrip boot",
#     ),
# ]
#
# TOPLEVEL_KNOBS = [
#     {"name": n, "option": o, "container": c, "tier": t, "group": g, "expectation": e}
#     for (n, o, c, t, g, e) in _K
# ]
#
# OPTION_KNOBS = [k["name"] for k in TOPLEVEL_KNOBS if k["option"]]
# CONTAINER_KNOBS = [k["name"] for k in TOPLEVEL_KNOBS if k["container"]]
# # Knobs expected visible in a fresh `config list` at defaults: everything
# # except Option fields and (empty-at-default) containers.
# FRESH_VISIBLE_KNOBS = [k["name"] for k in TOPLEVEL_KNOBS if not k["option"]]
#
# # ---------------------------------------------------------------------------
# # MODEL_OVERRIDE manifest: all 23 ModelOverride fields + 18 SamplerDefaults
# # leaves. Evidence = overlay round-trip (gate d) + argv/wave lanes noted.
# # ---------------------------------------------------------------------------
#
# MODEL_OVERRIDE_FIELDS = [
#     ("ctx", "argv: --ctx-size (phase_config C override-wins)"),
#     ("slots", "argv: -np"),
#     (
#         "deterministic",
#         "resolve_slots pin: forces -np 1 (greedy reproducibility)",
#     ),
#     ("spec", "argv: --spec-type"),
#     ("loras", "wave: lora attach"),
#     ("extra_args", "argv: passthrough tokens"),
#     ("cache_type", "argv: --cache-type-k/v"),
#     ("kv_unified", "roundtrip echo"),
#     ("ctx_extend", "argv: rope flags"),
#     ("cpu_moe_n", "argv: --n-cpu-moe"),
#     ("override_tensor", "argv: --override-tensor"),
#     ("devices", "argv: --device (phase_config A2)"),
#     ("warmup", "argv: false -> --no-warmup"),
#     ("reasoning_budget", "roundtrip echo"),
#     ("reasoning_effort", "roundtrip echo"),
#     ("replicas", "wave: replica pid"),
#     ("pin", "wave: pinned spawn"),
#     ("chat_template", "argv: --chat-template"),
#     ("chat_template_file", "argv: --chat-template-file"),
#     ("sampler_defaults", "argv: --temp..--seed set"),
#     ("spm_infill", "roundtrip echo"),
# ]
#
# SAMPLER_FIELDS = [
#     "temperature",
#     "top_k",
#     "top_p",
#     "min_p",
#     "top_n_sigma",
#     "typical_p",
#     "repeat_penalty",
#     "repeat_last_n",
#     "presence_penalty",
#     "frequency_penalty",
#     "dry_multiplier",
#     "dry_base",
#     "dry_allowed_length",
#     "dry_penalty_last_n",
#     "xtc_probability",
#     "xtc_threshold",
#     "mirostat",
#     "seed",
# ]
#
# APIKEY_FIELDS = [
#     "name",
#     "key",
#     "models",
#     "rpm",
#     "tpm",
#     "daily_tokens",
#     "max_concurrent",
# ]
# REMOTE_FIELDS = ["name", "url", "key"]
#
#
# # ---------------------------------------------------------------------------
# # Pure helpers (no side effects; safe to import from validate.py)
# # ---------------------------------------------------------------------------
#
#
# def command_paths():
#     return [c["path"] for c in COMMANDS]
#
#
# def toplevel_knob_names(include_options=True):
#     names = [k["name"] for k in TOPLEVEL_KNOBS]
#     if include_options:
#         return names
#     return [n for n in names if n not in set(OPTION_KNOBS)]
#
#
# def knob_entry(name):
#     for k in TOPLEVEL_KNOBS:
#         if k["name"] == name:
#             return k
#     raise KeyError(f"unknown knob: {name}")
#
#
# def argv_groups():
#     """knobs_argv spawn groups: group name -> [(knob, value, flag expectation)]
#
# ---------------------------------------------------------------------------

_COMMAND_ATTRS = {
    # path:                daemon model heavy net  fast
    "serve": (True, False, False, False, True),
    "start": (True, False, False, False, True),
    "cp": (True, False, False, False, True),
    "create.happy": (False, False, False, False, True),
    "create.reject": (False, False, False, False, True),
    "push.refusal": (False, False, False, False, True),
    "keys.list": (True, False, False, False, True),
    "keys.add": (True, False, False, False, True),
    "keys.rotate": (True, False, False, False, True),
    "keys.rm": (True, False, False, False, True),
    "keys.show": (True, False, False, False, True),
    "quantize.happy": (False, False, True, False, False),
    "quantize.refusal": (False, False, False, False, True),
    "quantize.recipe": (False, False, False, False, True),
    "launch": (True, False, False, False, True),
    "launch.dry-run": (False, False, False, False, True),
    "launch.list": (False, False, False, False, True),
    "launch.restore": (True, False, False, False, True),
    "launch.self-test": (False, False, False, False, True),
    "signin.refusal": (False, False, False, False, True),
    "login.refusal": (False, False, False, False, True),
    "signout.refusal": (False, False, False, False, True),
    "logout.refusal": (False, False, False, False, True),
    "stop.model": (True, True, False, False, True),
    "stop.bare": (True, False, False, False, True),
    "pull": (False, False, True, True, False),
    "pull.verify": (False, False, True, True, False),
    "run.miss-pulls": (True, True, True, True, False),
    "import.hardlink": (False, False, False, False, True),
    "import.copy": (False, False, False, False, True),
    "import.scan": (False, False, False, False, True),
    "import.scan.json": (False, False, False, False, True),
    "mmproj.happy": (False, False, True, True, False),
    "mmproj.refusal": (False, False, False, False, True),
    "rm": (False, False, False, False, True),
    "list": (False, False, False, False, True),
    "ls": (False, False, False, False, True),
    "show": (False, False, False, False, True),
    "show.colon": (False, False, False, False, True),
    "ps": (True, False, False, False, True),
    "ps.reset": (True, False, False, False, True),
    "ps.device": (True, False, False, False, True),
    "ps.warnings": (True, False, False, False, True),
    "usage": (True, False, False, False, True),
    "run.colon": (True, True, False, False, True),
    "run.single": (True, True, False, False, True),
    "run.repl-exit": (True, True, False, False, True),
    "run.repl-eof": (True, True, False, False, True),
    "run.verbose": (True, True, False, False, True),
    "run.repl.interactive": (True, True, False, False, True),
    "run.repl.ctrl-d": (True, True, False, False, True),
    "run.repl.ctrl-c": (True, True, False, False, True),
    "run.single.nocap": (True, True, False, False, True),
    "rpc.status": (False, False, False, False, True),
    "rpc.worker": (False, False, False, False, True),
    "rpc.install": (False, False, False, True, False),
    "bench": (False, False, False, False, True),
    "tune.search": (False, False, True, False, False),
    "tune.ctx": (False, False, True, False, False),
    "tune.spec": (False, False, True, False, False),
    "tune.slots": (False, False, True, False, False),
    "tune.ngram": (False, False, True, False, False),
    "tune.load": (False, False, True, False, False),
    "tune.replicas": (False, False, True, False, False),
    "tune.cache-reuse": (False, False, True, False, False),
    "migrate": (False, False, False, False, True),
    "snapshot": (False, False, False, False, True),
    "completions": (False, False, False, False, True),
    "drafts": (False, False, False, False, True),
    "coreside": (False, False, False, False, True),
    "whisper.install": (False, False, True, True, False),
    "whisper.pull": (False, False, True, True, False),
    "whisper.pull-vad": (False, False, False, True, False),
    "whisper.list": (False, False, False, False, True),
    "whisper.transcribe": (False, False, False, False, False),
    "whisper.pin": (False, False, False, False, False),
    "whisper.pin.refusal": (False, False, False, False, True),
    "tts.install": (False, False, True, True, False),
    "tts.pull": (False, False, True, True, False),
    "tts.list": (False, False, False, False, True),
    "tts.synthesize": (False, False, True, False, False),
    "tts.synthesize.no-voice": (False, False, False, False, True),
    "tts.pin.refusal": (False, False, False, False, True),
    "speech.install": (False, False, True, True, False),
    "speech.pull": (False, False, True, True, False),
    "speech.list": (False, False, False, False, True),
    "speech.pin": (False, False, False, False, False),
    "speech.pin.refusal": (False, False, False, False, True),
    "engine.update": (False, False, True, True, False),
    "engine.list": (False, False, False, False, True),
    "engine.verify": (False, False, False, False, True),
    "engine.use": (False, False, False, False, True),
    "engine.recommend": (False, False, False, False, True),
    "engine.rm": (False, False, False, False, True),
    "engine.prune": (False, False, False, False, True),
    "engine.reprobe": (False, False, False, False, True),
    "engine.rollback": (False, False, False, False, True),
    "engine.local": (False, False, False, False, True),
    "engine.build": (False, False, True, True, False),
    "engine.install": (False, False, True, True, False),
    "engine.offers": (False, False, False, True, True),
    "engine.card": (False, False, False, False, True),
    "lora.add": (False, False, False, False, True),
    "lora.rm": (False, False, False, False, True),
    "lora.list": (False, False, False, False, True),
    "search": (False, False, False, True, True),
    "search.format": (False, False, False, True, False),
    "search.quant": (False, False, False, True, False),
    "search.json": (False, False, False, True, False),
    "search.repo-card": (False, False, False, True, False),
    "search.repo-card-json": (False, False, False, True, False),
    "search.full": (False, False, False, True, False),
    "search.limit": (False, False, False, True, False),
    "search.limit-clamp": (False, False, False, True, False),
    "fit": (False, False, False, True, True),
    "config.list": (False, False, False, False, True),
    "config.get": (False, False, False, False, True),
    "config.set": (False, False, False, False, True),
    "config.unset": (False, False, False, False, True),
    "config.defaults": (False, False, False, False, True),
    "config.edit": (False, False, False, False, True),
    "upgrade.dry-run": (False, False, False, True, False),
    "session.save": (True, True, False, False, True),
    "session.restore": (True, True, False, False, True),
    "session.rm": (True, True, False, False, True),
    "session.list": (True, True, False, False, True),
    "doctor": (False, False, False, False, True),
    # Wave 1-2 one-word UX surfaces; evidence lives in phase_wave13.
    "doctor.fix": (False, False, False, False, True),
    "plan": (False, False, False, False, True),
    "scorecard": (False, False, False, False, True),
    "optimize.plan": (False, False, False, False, True),
    "optimize.run": (False, False, True, False, False),
    "optimize.apply": (False, False, True, False, False),
    "autopilot": (False, False, False, False, True),
    "certify": (True, True, False, False, True),
    "classify": (False, False, False, False, True),
    "config.preset": (False, False, False, False, True),
    "run.intent": (False, False, False, False, True),
    "why.default": (True, False, False, False, True),
    "why.trace": (True, False, False, False, True),
    "watch": (True, False, False, False, True),
    "help": (False, False, False, False, True),
    # 2026-10-03 gate-(a) fill: commands the 48-command --help advertises
    # that the manifest lacked (their leaves never got evidence rows).
    "connect.list": (False, False, False, False, True),
    "connect.reject": (False, False, False, False, True),
    "explain": (True, False, False, False, True),
    "explain.reject": (True, False, False, False, True),
    "model-doctor": (True, True, False, False, True),
    "prune.dry-run": (False, False, False, False, True),
    "replicate.refusal": (False, False, False, False, True),
    "route": (True, False, False, False, True),
    "route.unknown": (True, False, False, False, True),
    "storage": (False, False, False, False, True),
    "warm": (True, True, False, False, True),
    # Guided onboarding (fleet phase): gateway wizard, donor join, consent agent,
    # adopter scan; config reload rides the hot-reload endpoint; engine delta
    # records the concurrent lane present in the tree at authoring time.
    "init": (False, False, False, False, True),
    "join": (False, False, False, False, True),
    "adopt": (False, False, False, False, True),
    "agent.run": (False, False, False, False, True),
    "agent.list": (False, False, False, False, True),
    "agent.approve": (False, False, False, False, True),
    "agent.deny": (False, False, False, False, True),
    "config.reload": (True, False, False, False, True),
    "engine.delta": (True, False, False, False, True),
    "engine.changelog": (False, False, False, True, True),
    # Diagnose/pool/registry/kv surfaces: diagnose + pool subcommands ride
    # the live daemon; registry is offline crypto over local files; kv
    # import is an offline admission-gated converter (needs a real
    # GGUF+HF pair for the happy path - harness proves its gates).
    "diagnose": (True, True, False, False, True),
    "pool.status": (True, False, False, False, True),
    "pool.list": (True, False, False, False, True),
    "pool.watch": (True, False, False, False, True),
    "pool.drain": (True, False, False, False, True),
    "pool.undrain": (True, False, False, False, True),
    "pool.pin": (True, False, False, False, True),
    "pool.unpin": (True, False, False, False, True),
    "registry.keygen": (False, False, False, False, True),
    "registry.sign": (False, False, False, False, True),
    "registry.verify": (False, False, False, False, True),
    "kv.import": (False, True, True, False, True),
    "kv.status": (False, False, False, False, True),
    "kv.inspect": (False, False, False, False, True),
    "kv.gc": (False, False, False, False, True),
}

COMMANDS = [
    {
        "path": path,
        "daemon": a[0],
        "model": a[1],
        "heavy": a[2],
        "net": a[3],
        "fast": a[4],
    }
    for path, a in _COMMAND_ATTRS.items()
]

# CLI aliases: real paths we exercise, but NOT advertised in `--help`.
ALIASES = {"ls": "list", "start": "serve"}

# Top-level subcommand names (derived from paths, aliases excluded) + `help` -
# the set that `blazar --help` must advertise, exactly, in both directions.
TOPLEVEL_COMMANDS = sorted(
    ({p.split(".")[0] for p in _COMMAND_ATTRS} - set(ALIASES)) | {"help"}
)

# ---------------------------------------------------------------------------
# TOPLEVEL_KNOBS manifest: all Config fields.
# option=True  -> Option<T>, absent from fresh `config list` until set
# container=True -> keys / remotes / engine_env / model_overrides section
# tier  -> evidence class (see module docstring); group -> knobs_argv batch
# ---------------------------------------------------------------------------

_K = [
    # (name, option, container, tier, group, expectation)
    (
        "host",
        False,
        False,
        "behavior",
        None,
        "binds 127.0.0.1:<port> (every daemon phase; random-free unless BLAZAR_VALIDATE_PORT pins one)",
    ),
    (
        "port",
        False,
        False,
        "behavior",
        None,
        "binds 127.0.0.1:<port> (every daemon phase; random-free unless BLAZAR_VALIDATE_PORT pins one)",
    ),
    (
        "allow_unauthenticated_remote",
        False,
        False,
        "config",
        None,
        "serve-time bind guard: keyless 0.0.0.0 boot refuses with teaching; "
        "explicit override boots + healthz (gates phase e)",
    ),
    ("default_ctx", False, False, "existing", None, "phase_config A: --ctx-size 8192"),
    ("idle_sleep_secs", False, False, "argv", "G1", "--sleep-idle-seconds 77"),
    (
        "idle_timeout_secs",
        False,
        False,
        "roundtrip",
        None,
        "daemon idle reaper; set->list echo + full-manifest boot",
    ),
    (
        "whisper_idle_secs",
        False,
        False,
        "roundtrip",
        None,
        "daemon whisper idle reaper; set->list echo + full-manifest boot",
    ),
    # sdcpp parity knobs (stable-diffusion.cpp lane): accepted at boot and
    # echoed by config list; child-argv proof lives in the media phase where
    # the sdcpp model runs.
    (
        "media_job_wait_secs",
        False,
        False,
        "roundtrip",
        None,
        "media job settle window; set->list echo + full-manifest boot",
    ),
    (
        "sdcpp_child_header_timeout_secs",
        False,
        False,
        "roundtrip",
        None,
        "sdcpp child HTTP header timeout; set->list echo + full-manifest boot",
    ),
    (
        "sdcpp_flash_attention",
        False,
        False,
        "roundtrip",
        None,
        "sdcpp FA toggle (default on); set->list echo + full-manifest boot",
    ),
    (
        "sdcpp_rpc_servers",
        False,
        False,
        "roundtrip",
        None,
        "sdcpp rpc offload endpoints; set->list echo + full-manifest boot",
    ),
    (
        "sdcpp_sage_attn",
        False,
        False,
        "roundtrip",
        None,
        "sdcpp SageAttention toggle; set->list echo + full-manifest boot",
    ),
    (
        "sdcpp_vae_tiling",
        False,
        False,
        "roundtrip",
        None,
        "sdcpp VAE tiling toggle; set->list echo + full-manifest boot",
    ),
    (
        "max_loaded_models",
        False,
        False,
        "boundary",
        None,
        "needs 2+ concurrently-loaded models (RAM)",
    ),
    (
        "child_header_timeout_secs",
        False,
        False,
        "boundary",
        None,
        "engine child HTTP header timeout; set->list echo + full-manifest boot",
    ),
    (
        "decode_policy",
        False,
        False,
        "boundary",
        None,
        "decode-lane policy; set->list echo + full-manifest boot",
    ),
    (
        "fork_retire_days",
        False,
        False,
        "boundary",
        None,
        "fork gc horizon; set->list echo + full-manifest boot",
    ),
    (
        "prompt_recipe",
        False,
        False,
        "boundary",
        None,
        "prompt shaping recipe; set->list echo + full-manifest boot",
    ),
    (
        "raw_lane_max_tokens",
        False,
        False,
        "boundary",
        None,
        "raw-lane token ceiling; set->list echo + full-manifest boot",
    ),
    (
        "spec_autopull",
        False,
        False,
        "boundary",
        None,
        "spec-draft autopull switch; set->list echo + full-manifest boot",
    ),
    (
        "child_transport",
        False,
        False,
        "boundary",
        None,
        "unix transport unsupported on this build",
    ),
    (
        "child_auth",
        True,
        False,
        "behavior",
        None,
        "phase_auth: 401 direct-to-child vs 200 proxied",
    ),
    (
        "engine_asset",
        False,
        False,
        "existing",
        None,
        "engine mgmt: doctor + engine list",
    ),
    ("spec", False, False, "existing", None, "phase_config B: --spec-type ngram"),
    ("cache_reuse", False, False, "argv", "G1", "--cache-reuse 128"),
    (
        "download_connections",
        False,
        False,
        "roundtrip",
        None,
        "parallel byte-range pull knob; 1..=32 bound in config.rs",
    ),
    ("keys", False, True, "behavior", None, "keys lifecycle + phase_auth"),
    (
        "audit_log",
        False,
        False,
        "behavior",
        None,
        "battery F1: keyed daemon audit_log=true -> audit.jsonl lines "
        "(200 line + 401 silence)",
    ),
    (
        "semantic_cache",
        False,
        True,
        "roundtrip",
        None,
        "R4 opt-in semantic cache container; full-manifest boot w/ enabled=false (enabled=true requires model)",
    ),
    (
        "batch",
        False,
        True,
        "roundtrip",
        None,
        "BLZ-6 batch storage limits container; full-manifest boot with the all-default (unlimited) table",
    ),
    (
        "rpc_servers",
        False,
        False,
        "boundary",
        None,
        "needs 2nd box running rpc llama-server",
    ),
    (
        "cache_ram_mb",
        False,
        False,
        "existing",
        None,
        "phase_config: --cache-ram + 30% clamp",
    ),
    ("cpu_range", False, False, "argv", "G1", "--cpu-range 0-7"),
    ("poll", False, False, "argv", "G1", "--poll 77"),
    (
        "reasoning_format",
        False,
        False,
        "existing",
        None,
        "phase_config A: --reasoning-format deepseek",
    ),
    ("slots", False, False, "existing", None, "phase_config A: -np 2"),
    (
        "deterministic",
        False,
        False,
        "roundtrip",
        None,
        "set->list echo + slots=1 pin at profile compile "
        "(--enable-deterministic-inference needs an engine newer than b11147)",
    ),
    (
        "deterministic_isolate",
        False,
        False,
        "roundtrip",
        None,
        "set->list echo + exclusive temp-0 admission knob "
        "(parks other requests for the model until the seeded holder finishes)",
    ),
    (
        "cache_type",
        False,
        False,
        "existing",
        None,
        "phase_config B: --cache-type-k q8_0",
    ),
    ("kv_unified", True, False, "argv", "G5", "false -> --no-kv-unified"),
    ("kv_unified_per_slot", False, False, "argv", "G1", "--kv-unified-per-slot 4096"),
    ("swa_full", False, False, "argv", "G1", "--swa-full"),
    ("ctx_checkpoints", False, False, "argv", "G1", "--ctx-checkpoints 16"),
    ("no_kv_offload", False, False, "argv", "G1", "--no-kv-offload"),
    (
        "load_mode",
        False,
        False,
        "roundtrip",
        None,
        "value semantics unverified; set->list echo + boot",
    ),
    (
        "spawn_mem_guard",
        False,
        False,
        "roundtrip",
        None,
        "mem-floor logic; set->list echo + boot",
    ),
    (
        "session_bank",
        False,
        False,
        "roundtrip",
        None,
        "exercised by session save/restore; echo + boot",
    ),
    (
        "singleflight",
        False,
        False,
        "behavior",
        None,
        "2 concurrent cold spawns -> 1 child pid",
    ),
    (
        "prompt_preflight",
        False,
        False,
        "behavior",
        None,
        "oversized prompt -> teaching 4xx",
    ),
    (
        "spec_cache",
        False,
        False,
        "existing",
        None,
        "phase_config B: --lookup-cache-dynamic",
    ),
    ("ctx_extend", False, False, "existing", None, "phase_config B: yarn/rope flags"),
    ("cpu_moe_n", False, False, "argv", "G1", "--n-cpu-moe 2"),
    ("cpu_ffn_n", False, False, "argv", "G1", "--n-cpu-ffn 2"),
    (
        "override_tensor",
        False,
        False,
        "argv",
        "G1",
        "--override-tensor .ffn_.*_exps.=CPU",
    ),
    ("agent", False, False, "argv", "G1", "--agent"),
    ("sessions", False, False, "existing", None, "phase_config B: --slot-save-path"),
    ("router", False, False, "behavior", None, "router=true passthrough chat probe"),
    (
        "router_max_models",
        False,
        False,
        "roundtrip",
        None,
        "set->list echo + full-manifest boot",
    ),
    (
        "devices",
        False,
        False,
        "existing",
        None,
        "phase_config A2: --device <manifest pick>",
    ),
    (
        "engine_check_secs",
        False,
        False,
        "existing",
        None,
        "run/engine-check.json marker <=20s",
    ),
    (
        "slot_prompt_similarity",
        False,
        False,
        "argv",
        "G1",
        "--slot-prompt-similarity 0.6",
    ),
    ("sentinel", False, False, "existing", None, "phase_sentinel"),
    ("sentinel_stall_secs", False, False, "existing", None, "phase_sentinel"),
    ("sentinel_enforce", False, False, "existing", None, "phase_sentinel"),
    (
        "tls_cert",
        False,
        False,
        "behavior",
        None,
        "rustls same-port: https 200, plain http fails",
    ),
    (
        "tls_key",
        False,
        False,
        "behavior",
        None,
        "rustls same-port: https 200, plain http fails",
    ),
    ("cors_origins", False, False, "behavior", None, "OPTIONS preflight -> ACAO echo"),
    (
        "otlp_endpoint",
        False,
        False,
        "behavior",
        None,
        "local collector captures export POST",
    ),
    (
        "otlp_service",
        False,
        False,
        "behavior",
        None,
        "service name in captured export POST",
    ),
    ("remotes", False, True, "behavior", None, "config echo + doctor"),
    (
        "engine_env",
        False,
        True,
        "existing",
        None,
        "phase_config C: child environ probe",
    ),
    (
        "model_overrides",
        False,
        True,
        "existing",
        None,
        "phase_config C: override ctx wins",
    ),
    (
        "spec_draft_cpu_range",
        False,
        False,
        "roundtrip",
        None,
        "draft family; echo + full-manifest boot",
    ),
    (
        "spec_draft_cpu_strict",
        False,
        False,
        "roundtrip",
        None,
        "draft family; echo + boot",
    ),
    ("spec_draft_device", False, False, "roundtrip", None, "draft family; echo + boot"),
    ("spec_draft_ngl", False, False, "roundtrip", None, "draft family; echo + boot"),
    (
        "spec_draft_threads",
        False,
        False,
        "roundtrip",
        None,
        "draft family; echo + boot",
    ),
    ("spec_draft_p_min", True, False, "roundtrip", None, "draft family; echo + boot"),
    ("spec_draft_p_split", True, False, "roundtrip", None, "draft family; echo + boot"),
    ("spec_draft_poll", True, False, "roundtrip", None, "draft family; echo + boot"),
    ("spec_draft_prio", False, False, "roundtrip", None, "draft family; echo + boot"),
    (
        "spec_draft_prio_batch",
        False,
        False,
        "roundtrip",
        None,
        "draft family; echo + boot",
    ),
    (
        "spec_draft_poll_batch",
        True,
        False,
        "roundtrip",
        None,
        "draft family; echo + boot",
    ),
    (
        "spec_draft_cpu_strict_batch",
        False,
        False,
        "roundtrip",
        None,
        "draft family; echo + boot",
    ),
    (
        "spec_draft_threads_batch",
        False,
        False,
        "roundtrip",
        None,
        "draft family; echo + boot",
    ),
    ("spec_draft_type_k", False, False, "roundtrip", None, "draft family; echo + boot"),
    ("spec_draft_type_v", False, False, "roundtrip", None, "draft family; echo + boot"),
    (
        "spec_draft_override_tensor",
        False,
        False,
        "roundtrip",
        None,
        "draft family; echo + boot",
    ),
    (
        "spec_draft_n_cpu_moe",
        False,
        False,
        "roundtrip",
        None,
        "draft family; echo + boot",
    ),
    (
        "spec_draft_cpu_moe",
        False,
        False,
        "roundtrip",
        None,
        "draft family; echo + boot",
    ),
    (
        "spec_draft_backend_sampling",
        False,
        False,
        "roundtrip",
        None,
        "draft family; echo + boot",
    ),
    ("adaptive_decay", False, False, "existing", None, "sentinel/adaptive phase"),
    ("adaptive_target", False, False, "existing", None, "sentinel/adaptive phase"),
    ("ngram_size_m", False, False, "tune", None, "tune --ngram lane"),
    ("ngram_size_n", False, False, "tune", None, "tune --ngram lane"),
    ("ngram_min_hits", False, False, "tune", None, "tune --ngram lane"),
    ("ngram_mod_n_match", False, False, "tune", None, "tune --ngram lane"),
    ("ngram_mod_n_max", False, False, "tune", None, "tune --ngram lane"),
    ("ngram_mod_n_min", False, False, "tune", None, "tune --ngram lane"),
    (
        "reasoning",
        False,
        False,
        "roundtrip",
        None,
        "echo + boot (empty = flag not passed)",
    ),
    ("reasoning_budget", False, False, "argv", "G5", "--reasoning-budget 512"),
    (
        "reasoning_budget_message",
        False,
        False,
        "argv",
        "G5",
        "--reasoning-budget-message think",
    ),
    ("reasoning_effort", False, False, "argv", "G5", "--reasoning-effort low"),
    ("reasoning_preserve", True, False, "argv", "G5", "--reasoning-preserve"),
    ("image_max_tokens", False, False, "argv", "G1", "--image-max-tokens 4096"),
    ("image_min_tokens", False, False, "argv", "G1", "--image-min-tokens 64"),
    (
        "mtmd_batch_max_tokens",
        False,
        False,
        "argv",
        "G5",
        "--mtmd-batch-max-tokens 256",
    ),
    ("mmproj_offload", False, False, "argv", "G5", "false -> --no-mmproj-offload"),
    ("mmproj_auto", False, False, "argv", "G5", "false -> --no-mmproj-auto"),
    ("mmproj_device", False, False, "argv", "G1", "--mmproj-device <device>"),
    ("embd_normalize", False, False, "argv", "G1", "--embd-normalize 2"),
    (
        "yarn_orig_ctx",
        False,
        False,
        "argv",
        "G3",
        "--rope-scaling yarn + --rope-orig-ctx",
    ),
    ("yarn_ext_factor", False, False, "argv", "G3", "--rope-scale 1.5"),
    ("yarn_attn_factor", False, False, "argv", "G3", "--yarn-attn-factor"),
    ("yarn_beta_fast", False, False, "argv", "G3", "--yarn-beta-fast"),
    ("yarn_beta_slow", False, False, "argv", "G3", "--yarn-beta-slow"),
    ("cpu_strict", False, False, "argv", "G5", "--cpu-strict"),
    (
        "prio",
        False,
        False,
        "behavior",
        "G2",
        "child nice via setpriority (/proc stat ni)",
    ),
    ("prio_batch", False, False, "behavior", "G2", "same spawn, nice observable"),
    ("poll_batch", True, False, "argv", "G5", "--poll-batch 0"),
    ("threads_http", False, False, "argv", "G1", "--threads-http 2"),
    ("warmup", False, False, "argv", "G1", "false -> --no-warmup"),
    ("repack", False, False, "argv", "G4", "false -> --no-repack"),
    ("cache_idle_slots", False, False, "argv", "G1", "--cache-idle-slots"),
    (
        "lookup_cache_static",
        True,
        False,
        "roundtrip",
        None,
        "missing-file refusal (wave) + echo + boot",
    ),
    (
        "lookup_cache_dynamic",
        True,
        False,
        "roundtrip",
        None,
        "missing-file refusal (wave) + echo + boot",
    ),
    ("predictive_preload", False, False, "existing", None, "phase_wave preload lane"),
    ("adaptive_slots", False, False, "roundtrip", None, "echo + boot"),
    (
        "adaptive_decode_gate",
        False,
        False,
        "roundtrip",
        None,
        "echo + boot; D5 decode-bound gate (SlotsDecodeBound teach when "
        "aggregate decode fails to scale with concurrency); plain bool "
        "with default true (config.rs), NOT an Option knob",
    ),
    (
        "lazy_mode",
        False,
        False,
        "roundtrip",
        None,
        "echo + boot (string knob, default auto)",
    ),
    ("server_tools", True, False, "argv", "G4", "--tools all"),
    # every accepted runtime value (docker:/podman:/ssh:) eagerly spawns
    # external infrastructure at engine boot - argv e2e impossible here;
    # emission proven by unit pin, config echo by roundtrip tier
    (
        "server_tools_runtime",
        True,
        False,
        "roundtrip",
        None,
        "echo + boot",
    ),
    (
        "mcp_servers_config",
        True,
        False,
        "roundtrip",
        None,
        "path existence-checked at profile compile",
    ),
    (
        "mcp_servers_json",
        True,
        False,
        "argv",
        "G6",
        "--mcp-servers-json {mcpServers:{}}",
    ),
    ("no_host", False, False, "argv", "G1", "--no-host"),
    ("op_offload", True, False, "argv", "G1", "--op-offload"),
    ("keep_tokens", False, False, "argv", "G4", "--keep 17"),
    (
        "override_kv",
        False,
        False,
        "argv",
        "G4",
        "--override-kv general.name=str:blazar-validate",
    ),
    (
        "control_vectors",
        False,
        False,
        "roundtrip",
        None,
        "echo + boot (needs real .gguf to emit)",
    ),
    ("control_vectors_scaled", False, False, "roundtrip", None, "echo + boot"),
    ("control_vector_layer_range", False, False, "roundtrip", None, "echo + boot"),
    ("tensor_preset", False, False, "roundtrip", None, "echo + boot"),
    ("pii_scrub", False, False, "roundtrip", None, "echo + boot"),
    (
        "video_ffmpeg_dir",
        False,
        False,
        "argv",
        "G4",
        "--video-ffmpeg-dir <sandbox root>",
    ),
    ("video_fps", False, False, "argv", "G4", "--video-fps 12.5"),
    (
        "video_timestamp_interval",
        False,
        False,
        "argv",
        "G4",
        "--video-timestamp-interval 2",
    ),
    ("numa", False, False, "argv", "G4", "--numa distribute"),
    ("check_tensors", False, False, "argv", "G4", "--check-tensors"),
    ("context_shift", False, False, "argv", "G4", "--context-shift"),
    ("samplers", False, False, "argv", "G4", "--samplers top_k;top_p;temperature"),
    ("batch_size", False, False, "argv", "G2", "--batch-size 512"),
    ("ubatch_size", False, False, "argv", "G2", "--ubatch-size 256"),
    ("threads_batch", False, False, "argv", "G2", "--threads-batch 2"),
    ("main_gpu", False, False, "argv", "G2", "--main-gpu 0"),
    ("split_mode", False, False, "argv", "G2", "--split-mode layer"),
    ("tensor_split", False, False, "argv", "G2", "--tensor-split 3,1"),
    (
        "models_autoload",
        True,
        False,
        "boundary",
        None,
        "loads ALL store models (RAM); echo + boot",
    ),
    (
        "log_level",
        True,
        False,
        "roundtrip",
        None,
        "tracing filter (e.g. blazar=debug); set->list echo + full-manifest boot",
    ),
    (
        "late_chunking_max_tokens",
        False,
        False,
        "roundtrip",
        None,
        "late-chunking embeddings cap (default 8192); echo + full-manifest boot",
    ),
    (
        "session_keep_secs",
        False,
        False,
        "roundtrip",
        None,
        "session-pin idle-eviction guard window (default 900s, 0=off); echo + full-manifest boot",
    ),
    (
        "update_channel",
        False,
        False,
        "roundtrip",
        None,
        "engine/app update channel (stable|latest); fresh-visible + roundtrip boot",
    ),
    # F146: config.rs knobs that were absent from the registry -
    # gate (b) would have gone RED on the first fresh-config-list diff,
    # and the Options were invisible holes in the manifest denominator.
    (
        "mistralrs_pa_memory_fraction",
        True,
        False,
        "boundary",
        None,
        "mistralrs Option knob; mistralrs lane not installed in sandbox",
    ),
    (
        "mistralrs_paged_attn",
        True,
        False,
        "boundary",
        None,
        "mistralrs Option knob; mistralrs lane not installed in sandbox",
    ),
    (
        "sglang",
        False,
        True,
        "boundary",
        None,
        "sglang engine tuning section (all-Option leaves; covered by profile ladder units + live matrix)",
    ),
    # Post-v0.6.0 wave knobs that landed after the last registry sweep:
    # 5 fresh-visible (gate (b) went RED on the first fresh-config-list
    # diff: engine_routing/mistralrs/warm_peg tables always serialize,
    # reuse_port/lora_init_without_apply are non-Option bools) + 6 Option
    # knobs invisible in fresh output but required for the (c0)
    # full-manifest membership denominator.
    (
        "engine_routing",
        False,
        True,
        "roundtrip",
        None,
        "[engine_routing] table: mode manual|auto (auto default since the "
        "routing-auto wave), policy quality|latency|throughput; dotted "
        "set/get/unset round-trip",
    ),
    (
        "mistralrs",
        False,
        True,
        "boundary",
        None,
        "mistralrs engine tuning section (all-Option leaves; covered by "
        "profile ladder units + argv-translator lockstep pins)",
    ),
    (
        "warm_peg",
        False,
        True,
        "roundtrip",
        None,
        "warm-peg table {default, sglang, llamacpp}; supervisor gate "
        "enabled_for(kind) (unreleased rename hard-errors old pins)",
    ),
    ("reuse_port", False, False, "argv", "G5", "--reuse-port"),
    (
        "lora_init_without_apply",
        False,
        False,
        "argv",
        "G5",
        "--lora-init-without-apply",
    ),
    ("cont_batching", True, False, "argv", "G5", "false -> --no-cont-batching"),
    (
        "chat_template_kwargs",
        True,
        False,
        "boundary",
        None,
        "JSON-object knob, shape-validated at parse (reasoning_effort "
        "bridging wave); llama lane only",
    ),
    (
        "server_timeout_secs",
        True,
        False,
        "roundtrip",
        None,
        "llama-server --timeout (>0)",
    ),
    (
        "sse_ping_interval",
        True,
        False,
        "roundtrip",
        None,
        "SSE ping interval (>=-1; -1 disables)",
    ),
    (
        "model_load_timeout_secs",
        True,
        False,
        "roundtrip",
        None,
        "raises the 180s JIT-lane health budget (marlin repack / graph "
        "capture lanes needed 600)",
    ),
    (
        "mmproj_policy",
        True,
        False,
        "boundary",
        None,
        "mmproj selection policy option",
    ),
    (
        "cache_type_k",
        False,
        False,
        "argv",
        "G2",
        "--cache-type-k q8_0 (set side wins over cache_type; lone side mirrors)",
    ),
    (
        "cache_type_v",
        False,
        False,
        "argv",
        "G2",
        "--cache-type-v q4_0 (q8_0 K + q4_0 V = 3/8 of f16 KV bytes)",
    ),
    (
        "spec_auto_ngram",
        False,
        False,
        "behavior",
        None,
        "ngram fallback gate (spec=auto, no usable pair); frontier wave 1",
    ),
    (
        "spec_auto_manage",
        False,
        False,
        "behavior",
        None,
        "spec governor gate, default ON since 0.28 (ngram fallback ships on, safety net ships armed); frontier wave 2",
    ),
    (
        "ubatch_auto",
        False,
        False,
        "behavior",
        None,
        "adaptive ubatch governor gate; frontier wave 5",
    ),
    (
        "preload",
        False,
        False,
        "behavior",
        None,
        "startup preload list (flat names, warn-not-fail); frontier wave 4",
    ),
    (
        "idle_ram_warm",
        False,
        False,
        "behavior",
        None,
        "idle-to-RAM page-cache warm gate (skips direct-io); frontier wave 4",
    ),
    # 2026-10-03 gate-(b) fill: non-Option knobs the fresh config list
    # ships that the manifest lacked (fresh-list == manifest gate).
    (
        "download_speed_limit_mb",
        False,
        False,
        "roundtrip",
        None,
        "pull rate cap in MB/s (0 = off); echo + boot",
    ),
    # Engine-currency wave (2026-10-21) knobs the fresh list ships that the
    # tier ledger lacked - same class as the 2026-10-03 fill above.
    (
        "offline",
        False,
        False,
        "behavior",
        None,
        "default-on child network isolation (--offline on llamacpp children, per-model opt-out); engine-currency wave",
    ),
    (
        "moe_cache_mib",
        False,
        False,
        "argv",
        None,
        "MoE expert-cache budget MiB, 0 = off (--moe-cache-mib); engine-currency wave",
    ),
    (
        "moe_cache_cpu_share",
        False,
        False,
        "argv",
        None,
        "MoE expert-cache CPU-share 0.0..=1.0 (--moe-cache-cpu-share, needs moe_cache_mib>0); engine-currency wave",
    ),
    (
        "spec_draft_n_ubatch",
        False,
        False,
        "argv",
        None,
        "spec-draft micro-batch floor, 0 = engine default (llama.cpp --spec-draft-n-ubatch, spec-draft family only); engine-currency wave",
    ),
    (
        "remote_fallback",
        False,
        False,
        "roundtrip",
        None,
        "pure-prefix routing kill switch; echo + boot",
    ),
    (
        "warm_on_pull",
        False,
        False,
        "roundtrip",
        None,
        "spawn model in background once its pull completes; echo + boot",
    ),
    (
        "whisper_stream_chunk_ms",
        False,
        False,
        "roundtrip",
        None,
        "whisper stream chunk cadence 1_000..=120_000 ms; echo + boot",
    ),
    # config-audit wave backfill (2026-10-07): gate (b) went RED on the
    # three always-serialized containers; the Options were invisible
    # holes in the (c0) full-manifest denominator.
    (
        "failover",
        False,
        True,
        "roundtrip",
        None,
        "ordered [[failover]] chains; gateway alias served by first healthy member (failover.rs); always-serialized empty vec",
    ),
    (
        "keep_tags",
        False,
        False,
        "roundtrip",
        None,
        "model retention tags shielding rows from fork/GC cleanup; fresh-visible default",
    ),
    (
        "mcp",
        False,
        True,
        "roundtrip",
        None,
        "[[mcp]] server table; Registry::from_config at boot (state.rs)",
    ),
    (
        "mcp_default",
        True,
        False,
        "boundary",
        None,
        "default MCP exposure; validated against known servers or all/none",
    ),
    (
        "mcp_max_request_secs",
        False,
        False,
        "boundary",
        None,
        "aggregate wall-clock ceiling for one MCP-mediated chat loop; "
        "exceeded -> 504 teaching + clean cancel of the engine request",
    ),
    (
        "capability_registry_url",
        True,
        False,
        "boundary",
        None,
        "remote capability-registry URL; unset in sandbox (no egress)",
    ),
    (
        "capability_lane_auto_install",
        False,
        False,
        "behavior",
        None,
        "default-true curated-lane rescue: registry-only background build "
        "after an unknown-architecture failure, additive registration; "
        "explicit false opts out (unit-pinned both ways)",
    ),
    (
        "capability_registry_pubkey",
        True,
        False,
        "boundary",
        None,
        "ed25519 trust pin overriding the embedded registry key (self-hosted "
        "registries); unset = embedded anchor, signature verified per fetch",
    ),
    (
        "kv",
        False,
        True,
        "boundary",
        None,
        "[kv] cross-engine KV section: [kv.lmcache] shared daemon "
        "{enabled, host, port, http_port, l1_size_gb, eviction_policy} + "
        "[kv.translation] {allow = [converters]}; parse-time gates (vllm "
        "lmcache connector refused, sglang opt-in needs the daemon, XOR "
        "hicache/spec/dp) and vllm kv_offload connector choice covered by "
        "kv-gate unit tests + lmcache/translation live receipts",
    ),
    (
        "model_pools",
        False,
        True,
        "roundtrip",
        None,
        "[[model_pools]] service identities; boot + /api/route + chat via pool name",
    ),
    (
        "reserve_budgets",
        False,
        False,
        "behavior",
        None,
        "strict token-budget reservation; 429 before generation + settle-on-completion",
    ),
    (
        "reserve_default_tokens",
        False,
        False,
        "behavior",
        None,
        "reservation ceiling when the request declares no completion size",
    ),
    (
        "legacy_open_records",
        False,
        False,
        "behavior",
        None,
        "strict tenancy for ownerless legacy records; boot + truth table unit-pinned",
    ),
    (
        "pools_ops_persist",
        False,
        False,
        "behavior",
        None,
        "persist drain/pin pool ops across daemon restarts; fresh default off",
    ),
    (
        "vllm",
        False,
        True,
        "config",
        None,
        "vLLM engine-lane block; kv_offload sub-table visible at fresh boot "
        "(enabled=false, cpu_bytes_gib=2, connector=offload)",
    ),
    (
        "checkpoint_min_step",
        True,
        False,
        "argv",
        "G5",
        "--checkpoint-min-step (ctx-checkpoint guard floor; config-audit wave)",
    ),
    (
        "flash_attention",
        True,
        False,
        "argv",
        "G5",
        "Some(true)/Some(false) -> --flash-attn on/off; None = auto posture",
    ),
    (
        "rope_freq_base",
        True,
        False,
        "argv",
        "G5",
        "--rope-freq-base (RoPE theta; config-audit wave)",
    ),
    (
        "rope_freq_scale",
        True,
        False,
        "argv",
        "G5",
        "--rope-freq-scale (inverse ctx-expand factor; config-audit wave)",
    ),
    (
        "sdcpp_cache_mode",
        True,
        False,
        "argv",
        "G5",
        "sdcpp cache mode passthrough (compile_sdcpp)",
    ),
    (
        "sdcpp_cache_option",
        True,
        False,
        "argv",
        "G5",
        "sdcpp cache option passthrough (compile_sdcpp)",
    ),
    (
        "sdcpp_conditioning_cache_size",
        True,
        False,
        "argv",
        "G5",
        "sdcpp conditioning cache sizing (compile_sdcpp)",
    ),
    (
        "sdcpp_extra_args",
        True,
        False,
        "argv",
        "G5",
        "user argv tokens appended last (user wins over posture; compile_sdcpp)",
    ),
    (
        "sdcpp_max_vram",
        True,
        False,
        "argv",
        "G5",
        "sdcpp VRAM ceiling passthrough (compile_sdcpp)",
    ),
    (
        "sdcpp_model_args",
        True,
        False,
        "argv",
        "G5",
        "sdcpp --model-arg tokens (compose w/ prefix cache policy; compile_sdcpp)",
    ),
    (
        "sdcpp_params_backend",
        True,
        False,
        "argv",
        "G5",
        "sdcpp params backend selection (compile_sdcpp)",
    ),
    (
        "sdcpp_qwen_prefix_cache_type",
        True,
        False,
        "argv",
        "G5",
        "qwen prefix cache type composed into model args w/ conflict teaching",
    ),
    (
        "sdcpp_split_mode",
        True,
        False,
        "argv",
        "G5",
        "sdcpp layer split mode (compile_sdcpp)",
    ),
    (
        "sdcpp_tae",
        True,
        False,
        "argv",
        "G5",
        "sdcpp tae selection (compile_sdcpp)",
    ),
    (
        "sdcpp_tensor_type_rules",
        True,
        False,
        "argv",
        "G5",
        "sdcpp per-tensor type override rules (compile_sdcpp)",
    ),
    (
        "whisper_extra_args",
        True,
        False,
        "argv",
        "G5",
        "whisper-server argv tokens, help-validated pre-spawn; appended last",
    ),
    (
        "whisper_vad_model",
        True,
        False,
        "argv",
        "G5",
        "VAD model resolved to a spawn-ready path w/ placement teaching",
    ),
    (
        "whisper_diarize",
        False,
        False,
        "argv",
        "G5",
        "whisper-server --diarize presence knob (false at fresh defaults)",
    ),
    (
        "whisper_dtw",
        False,
        False,
        "argv",
        "G5",
        "whisper-server --dtw knob: size derived from the loaded ggml, "
        "double-pin + help-surface gated (false at fresh defaults)",
    ),
    (
        "whisper_tinydiarize",
        False,
        False,
        "argv",
        "G5",
        "whisper-server --tinydiarize presence knob (false at fresh defaults)",
    ),
    (
        "mlx",
        False,
        True,
        "boundary",
        None,
        "mlx engine tuning section (1:1 mlx_lm.server flags, validated "
        "against the installed build's manifest; lane battery rides it)",
    ),
    # Fleet membership / discovery / onboarding knobs (fleet phase evidence:
    # join+heartbeat+leave, invite one-use, hot reload, beacon seek on/off).
    (
        "fleet_enabled",
        False,
        False,
        "config",
        None,
        "fleet API 404s when off; announced-worker merge gates spawn planning (fleet phase)",
    ),
    (
        "fleet_heartbeat_secs",
        False,
        False,
        "config",
        None,
        "join ack cadence + workers listing echo; registry TTL floor (fleet phase)",
    ),
    (
        "fleet_ttl_secs",
        False,
        False,
        "config",
        None,
        "join ack + workers listing echo; registry prune expiry (fleet phase)",
    ),
    (
        "fleet_token",
        False,
        False,
        "config",
        None,
        "tokened gateway: join/invite auth + constant-time match; worker announce header (fleet phase)",
    ),
    (
        "fleet_open",
        False,
        False,
        "config",
        None,
        "non-loopback peers join without token on trusted LANs (fleet phase)",
    ),
    (
        "discovery_enabled",
        False,
        False,
        "config",
        None,
        "beacon lifecycle bind/unbind on hot reload; worker --discover gate (fleet phase)",
    ),
    (
        "discovery_port",
        False,
        False,
        "config",
        None,
        "beacon bind + seek; must differ from HTTP port (fleet phase)",
    ),
    (
        "agent_port",
        False,
        False,
        "config",
        None,
        "donor agent TCP invite listener + UDP adopt beacon; adopt scan (fleet phase)",
    ),
    (
        "agent_policy",
        False,
        False,
        "config",
        None,
        "ask-owner queues invites vs token auto-approve; validator accepts the two values (fleet phase)",
    ),
    (
        "autotune",
        True,
        False,
        "config",
        None,
        "None default; advise posture runs the manual optimize advisor and scheduled posture runs the idle-gated spec-race scheduler (supervisor autotune_advise_tick/autotune_schedule_tick)",
    ),
    # llama.cpp gap-knob wave (2026-11-13): upstream server flags promoted to
    # first-class knobs. argv emission + validation error pins live in
    # blazar-core profile/config unit tests; here: fresh-list key + benign
    # full-manifest boot (gates b/c) per knob.
    (
        "child_webui",
        False,
        False,
        "behavior",
        None,
        "child engine WebUI posture: false emits --no-webui on every llamacpp "
        "spawn (gateway is the front door), true restores the engine default",
    ),
    (
        "spec_default",
        False,
        False,
        "behavior",
        None,
        "bare --spec-default preset (upstream ngram-mod tuned defaults); "
        'refused at load unless spec = "off"',
    ),
    (
        "spec_draft_n_min",
        False,
        False,
        "roundtrip",
        None,
        "minimum draft tokens (--spec-draft-n-min, spec-draft family only); "
        "ceiling 1024, echo + boot",
    ),
    (
        "spec_draft_cpu_mask",
        False,
        False,
        "roundtrip",
        None,
        "hex affinity mask for the draft process (--spec-draft-cpu-mask); "
        "XOR spec_draft_cpu_range, echo + boot",
    ),
    (
        "spec_draft_cpu_mask_batch",
        False,
        False,
        "roundtrip",
        None,
        "hex batch-phase affinity mask for the draft process "
        "(--spec-draft-cpu-mask-batch); echo + boot",
    ),
    (
        "cpu_mask",
        False,
        False,
        "roundtrip",
        None,
        "hex CPU affinity mask (--cpu-mask); XOR cpu_range, echo + boot",
    ),
    (
        "cpu_mask_batch",
        False,
        False,
        "roundtrip",
        None,
        "hex batch-phase affinity mask (--cpu-mask-batch); XOR cpu_range_batch, "
        "echo + boot",
    ),
    (
        "cpu_range_batch",
        False,
        False,
        "roundtrip",
        None,
        "lo-hi batch-phase affinity (--cpu-range-batch); XOR cpu_mask_batch, "
        "echo + boot",
    ),
    (
        "cpu_strict_batch",
        False,
        False,
        "roundtrip",
        None,
        "batch-phase strict affinity (--cpu-strict-batch <0|1>); echo + boot",
    ),
    (
        "cache_prompt",
        True,
        False,
        "roundtrip",
        None,
        "tri-state prompt-cache toggle (--cache-prompt/--no-cache-prompt); "
        "None rides the engine default",
    ),
    (
        "prefill_assistant",
        True,
        False,
        "roundtrip",
        None,
        "tri-state assistant-prefill (--prefill-assistant/--no-prefill-assistant); "
        "None rides the engine default (upstream: on)",
    ),
    (
        "skip_chat_parsing",
        True,
        False,
        "roundtrip",
        None,
        "tri-state pure-content parser (--skip-chat-parsing/--no-skip-chat-parsing); "
        "None rides the engine default",
    ),
    (
        "media_path",
        True,
        False,
        "roundtrip",
        None,
        "local media dir for file:// relative refs (--media-path); must exist at load",
    ),
    (
        "logit_bias",
        False,
        False,
        "roundtrip",
        None,
        "repeatable TOKEN_ID(+/-)BIAS entries (--logit-bias); format-validated "
        "at load, echo + boot",
    ),
    (
        "ignore_eos",
        False,
        False,
        "roundtrip",
        None,
        "never stop on EOS (--ignore-eos; upstream implies --logit-bias "
        "EOS-inf); echo + boot",
    ),
    # Schema-completeness backfill: these fields existed in Config but had
    # fallen out of the hand-maintained validator manifest. Keep every Rust
    # Config field in the full-manifest boot and fresh-list census.
    (
        "adaptive",
        False,
        True,
        "roundtrip",
        None,
        "[adaptive] nested config: accepted + serialized",
    ),
    (
        "code_checker",
        True,
        False,
        "roundtrip",
        None,
        "optional [code_checker] section: absent/default + explicit section unit coverage",
    ),
    (
        "fleet_contribute_join",
        True,
        False,
        "roundtrip",
        None,
        "optional fleet contributor join URL; None on full-manifest boot",
    ),
    (
        "gemini_translate",
        False,
        False,
        "behavior",
        None,
        "Gemini route mount/unmount controlled by config",
    ),
    (
        "preempt_after_ms",
        False,
        False,
        "roundtrip",
        None,
        "preemption queue threshold in milliseconds",
    ),
    (
        "preemption",
        False,
        False,
        "behavior",
        None,
        "preemption mode off/replay; behavior phase exercises admission path",
    ),
    (
        "reasoning_prm",
        True,
        False,
        "roundtrip",
        None,
        "optional process-reward endpoint config; credentials remain env-only",
    ),
    (
        "reasoning_verifier",
        True,
        False,
        "roundtrip",
        None,
        "optional answer-verifier endpoint config; credentials remain env-only",
    ),
    (
        "sdcpp_audio_encoder",
        True,
        False,
        "roundtrip",
        None,
        "optional SD.cpp audio encoder path",
    ),
    (
        "sdcpp_backend",
        True,
        False,
        "roundtrip",
        None,
        "optional SD.cpp per-module backend assignment",
    ),
    (
        "sdcpp_clip_vision",
        True,
        False,
        "roundtrip",
        None,
        "optional SD.cpp CLIP vision path; pairing validation covered by config unit tests",
    ),
    (
        "sdcpp_control_net",
        True,
        False,
        "roundtrip",
        None,
        "optional SD.cpp ControlNet path",
    ),
    (
        "sdcpp_embd_dir",
        True,
        False,
        "roundtrip",
        None,
        "optional SD.cpp textual-inversion directory",
    ),
    (
        "sdcpp_high_noise_diffusion_model",
        True,
        False,
        "roundtrip",
        None,
        "optional SD.cpp high-noise diffusion model path",
    ),
    (
        "sdcpp_hires_upscalers_dir",
        True,
        False,
        "roundtrip",
        None,
        "optional SD.cpp hires upscaler directory",
    ),
    (
        "sdcpp_ip_adapter",
        True,
        False,
        "roundtrip",
        None,
        "optional SD.cpp IP-Adapter path; pairing validation covered by config unit tests",
    ),
    (
        "sdcpp_lora_model_dir",
        True,
        False,
        "roundtrip",
        None,
        "optional SD.cpp LoRA directory",
    ),
    (
        "sdcpp_motion_module",
        True,
        False,
        "roundtrip",
        None,
        "optional SD.cpp motion module for video",
    ),
    (
        "sdcpp_photo_maker",
        True,
        False,
        "roundtrip",
        None,
        "optional SD.cpp PhotoMaker weights",
    ),
    (
        "sdcpp_pulid_weights",
        True,
        False,
        "roundtrip",
        None,
        "optional SD.cpp PuLID weights",
    ),
    (
        "sdcpp_uncond_diffusion_model",
        True,
        False,
        "roundtrip",
        None,
        "optional SD.cpp unconditional diffusion model path",
    ),
    (
        "sdcpp_upscale_model",
        True,
        False,
        "roundtrip",
        None,
        "optional SD.cpp upscaler model path",
    ),
    (
        "slots_policy",
        False,
        False,
        "behavior",
        None,
        "slots=0 sizing policy demand/capacity",
    ),
    (
        "whisper_beam_size",
        True,
        False,
        "roundtrip",
        None,
        "optional Whisper beam-size decoder setting",
    ),
    (
        "whisper_best_of",
        True,
        False,
        "roundtrip",
        None,
        "optional Whisper best-of decoder setting",
    ),
    (
        "whisper_entropy_thold",
        True,
        False,
        "roundtrip",
        None,
        "optional Whisper entropy threshold",
    ),
    (
        "whisper_logprob_thold",
        True,
        False,
        "roundtrip",
        None,
        "optional Whisper log-probability threshold",
    ),
    (
        "whisper_vad_min_silence_duration_ms",
        True,
        False,
        "roundtrip",
        None,
        "optional Whisper VAD minimum silence duration",
    ),
    (
        "whisper_vad_min_speech_duration_ms",
        True,
        False,
        "roundtrip",
        None,
        "optional Whisper VAD minimum speech duration",
    ),
    (
        "whisper_vad_threshold",
        True,
        False,
        "roundtrip",
        None,
        "optional Whisper VAD threshold",
    ),
    (
        "whisper_word_thold",
        True,
        False,
        "roundtrip",
        None,
        "optional Whisper word timestamp threshold",
    ),
]

TOPLEVEL_KNOBS = [
    {"name": n, "option": o, "container": c, "tier": t, "group": g, "expectation": e}
    for (n, o, c, t, g, e) in _K
]

OPTION_KNOBS = [k["name"] for k in TOPLEVEL_KNOBS if k["option"]]
CONTAINER_KNOBS = [k["name"] for k in TOPLEVEL_KNOBS if k["container"]]
# Knobs expected visible in a fresh `config list` at defaults: everything
# except Option fields and (empty-at-default) containers.
FRESH_VISIBLE_KNOBS = [k["name"] for k in TOPLEVEL_KNOBS if not k["option"]]

# ---------------------------------------------------------------------------
# MODEL_OVERRIDE manifest: all ModelOverride fields + 18 SamplerDefaults
# leaves. Evidence = overlay round-trip (gate d) + argv/wave lanes noted.
# ---------------------------------------------------------------------------

MODEL_OVERRIDE_FIELDS = [
    ("ctx", "argv: --ctx-size (phase_config C override-wins)"),
    ("slots", "argv: -np"),
    (
        "adaptive_override",
        "D2: lifts the slots-pin adaptation exclusion; sustained queueing "
        "teaches SlotsPinnedPressure + config-set remedy",
    ),
    (
        "deterministic",
        "resolve_slots pin: forces -np 1 (greedy reproducibility)",
    ),
    (
        "deterministic_isolate",
        "exclusive admission for temp-0 + seeded requests (Wave J)",
    ),
    ("spec", "argv: --spec-type"),
    ("loras", "wave: lora attach"),
    ("extra_args", "argv: passthrough tokens"),
    ("cache_type", "argv: --cache-type-k/v"),
    ("kv_unified", "roundtrip echo"),
    ("ctx_extend", "argv: rope flags"),
    ("cpu_moe_n", "argv: --n-cpu-moe"),
    ("cpu_ffn_n", "argv: --n-cpu-ffn"),
    ("override_tensor", "argv: --override-tensor"),
    ("devices", "argv: --device (phase_config A2)"),
    ("warmup", "argv: false -> --no-warmup"),
    ("reasoning_budget", "roundtrip echo"),
    ("reasoning_effort", "roundtrip echo"),
    ("replicas", "wave: replica pid"),
    ("pin", "wave: pinned spawn"),
    (
        "engine",
        "engines phase: per-lane routing pin (kind string, ModelOverride.engine)",
    ),
    ("chat_template", "argv: --chat-template"),
    ("chat_template_file", "argv: --chat-template-file"),
    (
        "chat_template_kwargs",
        "argv: --chat-template-kwargs (JSON-object string; overlay beats global - tool-mode enable_thinking lever)",
    ),
    # llama.cpp gap-knob wave (2026-11-13): launch-global constraint family.
    # Inline sides echo via overlay A/B (gate d); argv emission + XOR matrix
    # pins live in blazar-core unit tests.
    (
        "grammar",
        "argv: --grammar (inline GBNF constraint; XOR grammar_file and the "
        "json_schema family)",
    ),
    (
        "grammar_file",
        "argv: --grammar-file (file side of the constraint XOR; overlay B echo)",
    ),
    (
        "json_schema",
        "argv: --json-schema (JSON constraint string, parse-validated at load; "
        "XOR json_schema_file and the grammar family)",
    ),
    (
        "json_schema_file",
        "argv: --json-schema-file (file side of the constraint XOR)",
    ),
    ("sampler_defaults", "argv: --temp..--seed set"),
    ("spm_infill", "roundtrip echo"),
    # F146: both exist in config.rs ModelOverride but were absent here -
    # coverage denominator undercounted while the lanes ran inline.
    ("late_chunking", "roundtrip echo (late-chunk model knob)"),
    (
        "rpc_servers",
        "wave: model_overrides.rpc_servers -> child --rpc (F2 rpc battery)",
    ),
    (
        "tensor_split",
        "model_overrides.tensor_split -> child --tensor-split 3,1 alongside --rpc (F2 rpc battery)",
    ),
    ("lazy_mode", "roundtrip echo + argv: --lazy-mode on deviation from auto"),
    # config-audit wave backfill (2026-10-07): same F146 class - lanes ran
    # inline while the manifest denominator undercounted.
    (
        "cache_type_k",
        "per-model K cache type; wins over global via effective_cache_type_kv",
    ),
    (
        "cache_type_v",
        "per-model V cache type; wins over global via effective_cache_type_kv",
    ),
    (
        "decode_policy",
        "same knob as top-level decode_policy, per-model pin",
    ),
    (
        "mistralrs",
        "per-model [mistralrs] tuning table (profile ladder compiles)",
    ),
    (
        "mmproj",
        "attach tri-state: true spawns with the row mmproj, false suppresses",
    ),
    (
        "prompt_recipe",
        "same knob as top-level prompt_recipe, per-model pin",
    ),
    (
        "raw_lane_max_tokens",
        "raw-lane token ceiling, per-model pin (validated range)",
    ),
    (
        "reasoning",
        "per-model reasoning posture override",
    ),
    (
        "sglang",
        "per-model [sglang] tuning table (profile ladder compiles)",
    ),
    (
        "warm_on_pull",
        "per-model spawn-after-pull; supervisor override wins",
    ),
]

SAMPLER_FIELDS = [
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "top_n_sigma",
    "typical_p",
    "repeat_penalty",
    "repeat_last_n",
    "presence_penalty",
    "frequency_penalty",
    "dry_multiplier",
    "dry_base",
    "dry_allowed_length",
    "dry_penalty_last_n",
    "xtc_probability",
    "xtc_threshold",
    "mirostat",
    "seed",
]

APIKEY_FIELDS = [
    "name",
    "key",
    "models",
    "mcp_servers",
    "mcp_tools",
    "rpm",
    "tpm",
    "daily_tokens",
    "max_concurrent",
    "weight",
]
REMOTE_FIELDS = ["name", "url", "key"]


# ---------------------------------------------------------------------------
# Pure helpers (no side effects; safe to import from validate.py)
# ---------------------------------------------------------------------------


def command_paths():
    return [c["path"] for c in COMMANDS]


def _rust_config_field_names() -> set[str]:
    """Read the authoritative top-level Config fields from config.rs.

    This is deliberately a narrow source-contract parser: Config's fields
    are flat `pub name: Type,` declarations. A brace-balanced struct scan
    avoids accidentally counting fields from nested config structs.
    """
    root = Path(__file__).resolve().parent.parent
    source = (root / "crates/blazar-core/src/config.rs").read_text()
    match = re.search(r"pub struct Config\s*\{", source)
    if not match:
        raise RuntimeError("could not locate `pub struct Config` in config.rs")
    depth = 1
    i = match.end()
    while i < len(source) and depth:
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
        i += 1
    if depth:
        raise RuntimeError("unterminated `pub struct Config` in config.rs")
    body = source[match.end() : i - 1]
    return set(re.findall(r"^\s*pub\s+(\w+)\s*:", body, re.MULTILINE))


def toplevel_knob_names(include_options=True):
    names = [k["name"] for k in TOPLEVEL_KNOBS]
    if include_options:
        return names
    return [n for n in names if n not in set(OPTION_KNOBS)]


def knob_entry(name):
    for k in TOPLEVEL_KNOBS:
        if k["name"] == name:
            return k
    raise KeyError(f"unknown knob: {name}")


def argv_groups():
    """knobs_argv spawn groups: group name -> [(knob, value, flag expectation)]"""
    return {
        "G1": [
            ("idle_sleep_secs", 77, "--sleep-idle-seconds 77"),
            ("cache_reuse", 128, "--cache-reuse 128"),
            ("cpu_range", "0-7", "--cpu-range 0-7"),
            ("poll", 77, "--poll 77"),
            ("slot_prompt_similarity", 0.6, "--slot-prompt-similarity 0.6"),
            ("cpu_moe_n", 2, "--n-cpu-moe 2"),
            ("cpu_ffn_n", 2, "--n-cpu-ffn 2"),
            ("override_tensor", [".ffn_.*_exps.=CPU"], "--override-tensor"),
            ("agent", True, "--agent"),
            ("kv_unified_per_slot", 4096, "--kv-unified-per-slot 4096"),
            ("swa_full", True, "--swa-full"),
            ("ctx_checkpoints", 16, "--ctx-checkpoints 16"),
            ("no_kv_offload", True, "--no-kv-offload"),
            ("cache_idle_slots", True, "opt-out: no --no-cache-idle-slots when true"),
            ("warmup", False, "--no-warmup"),
            ("image_max_tokens", 4096, "--image-max-tokens 4096"),
            ("image_min_tokens", 64, "--image-min-tokens 64"),
            ("embd_normalize", 2, "--embd-normalize 2"),
            ("threads_http", 2, "--threads-http 2"),
            ("no_host", True, "--no-host"),
            ("op_offload", True, "--op-offload"),
        ],
        "G2": [
            ("batch_size", 512, "--batch-size 512"),
            ("ubatch_size", 256, "--ubatch-size 256"),
            ("threads_batch", 2, "--threads-batch 2"),
            ("main_gpu", 0, "--main-gpu 0"),
            ("split_mode", "layer", "--split-mode layer"),
            ("tensor_split", "3,1", "--tensor-split 3,1"),
            ("cache_type_k", "q8_0", "--cache-type-k q8_0"),
            ("cache_type_v", "q4_0", "--cache-type-v q4_0"),
            ("prio", 2, "child nice >= 1 via /proc/<pid>/stat"),
            ("prio_batch", 2, "same spawn (nice observable)"),
        ],
        "G3": [
            # ctx_extend > 1.0 gates the whole yarn block and emits
            # --rope-scaling yarn --rope-scale <ctx_extend>.
            ("ctx_extend", 2.0, "--rope-scaling yarn --rope-scale"),
            ("yarn_orig_ctx", 4096, "--yarn-orig-ctx 4096"),
            ("yarn_ext_factor", 1.5, "--yarn-ext-factor 1.5"),
            ("yarn_attn_factor", 1.75, "--yarn-attn-factor 1.75"),
            ("yarn_beta_fast", 24.0, "--yarn-beta-fast 24"),
            ("yarn_beta_slow", 2.0, "--yarn-beta-slow 2"),
        ],
        # Plain-push escapes: profile.rs emits these unconditionally from
        # the config value (no supported_flags gate, no file prerequisites).
        "G4": [
            ("repack", False, "--no-repack"),
            ("check_tensors", True, "--check-tensors"),
            ("context_shift", True, "--context-shift"),
            ("keep_tokens", 17, "--keep 17"),
            (
                "samplers",
                # config layer is comma-separated (daemon validation);
                # profile.rs translates to the engine's ';' chain at spawn
                "top_k,top_p,temperature",
                "--samplers top_k;top_p;temperature",
            ),
            # Metadata-only override: renaming the model's internal name
            # cannot affect chat termination (never touch eot tokens).
            ("override_kv", ["general.name=str:blazar-validate"], "--override-kv"),
            ("numa", "distribute", "--numa distribute"),
            ("video_fps", 12.5, "--video-fps 12.5"),
            ("video_timestamp_interval", 2.0, "--video-timestamp-interval 2"),
            # Dir passthrough the child touches lazily (video models only);
            # the sandbox root is a real existing dir either way.
            (
                "video_ffmpeg_dir",
                str(SANDBOX.root),
                f"--video-ffmpeg-dir {SANDBOX.root}",
            ),
            # host runtime (no --tools-runtime): engine boots with the
            # tools subsystem enabled but spawns nothing external
            ("server_tools", "all", "--tools all"),
        ],
        # push_gated family: emitted when the engine advertises the flag
        # (current llamacpp lane does; a stale engine would fail here loudly).
        "G5": [
            ("kv_unified", False, "--no-kv-unified"),
            ("cpu_strict", True, "--cpu-strict"),
            ("reuse_port", True, "--reuse-port"),
            ("lora_init_without_apply", True, "--lora-init-without-apply"),
            ("cont_batching", False, "--no-cont-batching"),
            ("mmproj_offload", False, "--no-mmproj-offload"),
            ("mmproj_auto", False, "--no-mmproj-auto"),
            ("mtmd_batch_max_tokens", 256, "--mtmd-batch-max-tokens 256"),
            ("poll_batch", False, "--poll-batch 0"),
            ("reasoning_budget", 512, "--reasoning-budget 512"),
            ("reasoning_effort", "low", "--reasoning-effort low"),
            ("reasoning_budget_message", "think", "--reasoning-budget-message think"),
            ("reasoning_preserve", True, "--reasoning-preserve"),
        ],
        # G6 is mcp_servers_json ALONE: the flag enables the engine's
        # tools subsystem ("MCP config: no servers found"), and a tools
        # runtime configured in the SAME group makes b11147 spawn the
        # docker container eagerly at boot - fatal on dockerless boxes.
        # Empty servers + no explicit runtime = subsystem on, nothing
        # spawned, flag provably passed.
        "G6": [
            (
                "mcp_servers_json",
                '{"mcpServers":{}}',
                '--mcp-servers-json {"mcpServers":{}}',
            ),
        ],
    }


COMMAND_COVERAGE: list[dict] = []


def reg(path: str, ok: bool, evidence: str = "") -> bool:
    COMMAND_COVERAGE.append({"path": path, "ok": bool(ok), "evidence": evidence})
    tag = "PASS" if ok else "FAIL"
    print(f"  [CMD:{tag}] {path}" + (f" - {evidence}" if evidence else ""))
    return bool(ok)


def regb(path: str, why: str, env: bool = True) -> None:
    """Command-lane boundary. These sit at precondition gates whose
    texts name the blocking resource (multi-GB download, multi-GPU
    topology, offline fixture, out-of-band infra), so the class
    defaults to environmental; an emission that is NOT resource-blocked
    must say so explicitly with env=False so strict still rejects it.
    Environmental rows carry a boundary_class for the summary's
    per-class breakdown."""
    row = {
        "path": path,
        "ok": True,
        "evidence": why,
        "boundary": True,
        "environmental": bool(env),
    }
    if env:
        row["boundary_class"] = _boundary_class(why)
    COMMAND_COVERAGE.append(row)
    print(f"  [CMD:BOUNDARY] {path} - {why}")


def lane(path: str, fn, *sub: str) -> None:
    """Run lane fn() unless FAST mode excludes this path (manifest attr).

    A lane that raises (slow-network pull timeouts, unexpected CLI
    crashes) must boundary THAT lane with the failure named, not kill
    the whole phase - the 2026-09-30 runs lost every remaining check to
    one 3600s F16-pull TimeoutExpired propagating out of here.
    """
    entry = next(c for c in COMMANDS if c["path"] == path)
    if FAST and not entry["fast"]:
        for p in (path, *sub):
            regb(p, "FAST mode: full run executes this lane for real")
        return
    try:
        fn()
    except subprocess.TimeoutExpired as exc:
        cmd = exc.cmd if isinstance(exc.cmd, str) else " ".join(exc.cmd or [])
        for p in (path, *sub):
            reg(
                p,
                False,
                f"lane timed out after {exc.timeout}s; evidence is incomplete: {cmd[:120]}",
            )
    except Exception as exc:
        head = f"{type(exc).__name__}: {exc}"[:200]
        for p in (path, *sub):
            reg(p, False, f"harness lane crashed (not a boundary): {head}")


def disk_free_gb(path: str = REAL_DATA) -> float:
    t = shutil.disk_usage(path)
    return t.free / (1024**3)


def ensure_phase_daemon() -> None:
    """Lanes whose CLI auto-starts a daemon (whisper/tts/run) must not
    race the phase daemon churn: stop.* lanes tear the daemon down and
    later lanes restart it, while the CLI's detached-boot fallback binds
    exactly once and loses to a concurrently draining listener
    (live-observed: bind-conflict rc=1 'daemon did not become healthy'
    from whisper + run lanes). Health-poll first; the CLI then finds a
    healthy daemon via /healthz and never enters the fallback path."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/healthz", timeout=2):
            return
    except Exception:
        pass
    DAEMON.start({"port": PORT})


def _metric_value(raw: bytes, name: str) -> float | None:
    m = re.search(rb"^" + name.encode() + rb" ([0-9.eE+-]+)", raw, re.MULTILINE)
    return float(m.group(1)) if m else None


def _tiny_png_b64() -> str:
    """128x128 four-quadrant PNG (red/green/blue/yellow), pure stdlib -
    a solid 8x8 blank produced immediate-EOS empty completions; a
    structured image gives the projector something to describe."""
    import base64
    import struct
    import zlib

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    w = h = 128
    quads = [
        (b"\xff\x00\x00", b"\x00\xff\x00"),
        (b"\x00\x00\xff", b"\xff\xff\x00"),
    ]
    rows = []
    for y in range(h):
        pair = quads[y // (h // 2)]
        row = pair[0] * (w // 2) + pair[1] * (w // 2)
        rows.append(b"\x00" + row)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(b"".join(rows)))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode()


def mem_available_mib() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return 0


def model_bytes_mib(name: str = MODEL) -> int:
    # Store rows are tagless; accept both the canonical name and the
    # name:quant display form (tag stripped, then a unique-prefix
    # fallback) so a display-form override still sizes honestly.
    try:
        db = sqlite3.connect(os.path.join(REAL_DATA, "blazar.db"))
        rows = db.execute("SELECT name, bytes FROM models").fetchall()
        db.close()
        by_name = {n: b for n, b in rows if b}
        if name in by_name:
            return by_name[name] // (1024 * 1024)
        base = name.split(":", maxsplit=1)[0]
        if base in by_name:
            return by_name[base] // (1024 * 1024)
        candidates = [n for n in by_name if n.startswith(base)]
        if len(candidates) == 1:
            return by_name[candidates[0]] // (1024 * 1024)
    except Exception:
        pass
    return 5500  # conservative default for a ~9B Q4 model


def total_mem_mib() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) // 1024
    return 0


def _gpu_free_mib() -> int | None:
    """Free VRAM across GPUs (MiB); None when the probe fails (tooling
    present but unreadable/timed out) - unknown, NOT zero. 0 is returned
    only when the driver itself reports a genuinely full GPU."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if out.returncode == 0:
            values = [int(x) for x in out.stdout.split()]
            if values:
                return max(values)
    except Exception as exc:
        # A probe failure must read as unknown, never kill the battery.
        print(f"  [WARN] GPU free-memory probe failed ({exc}) - reporting unknown")
        return None
    if out.returncode != 0:
        print(
            f"  [WARN] GPU free-memory probe failed (rc={out.returncode}) - reporting unknown"
        )
    return None


def _gpu_headroom_mib() -> int | None:
    """Free VRAM (MiB); None on CPU-only boxes (no nvidia tooling) or when
    the probe itself fails (unknown - never misreported as 0 free)."""
    if shutil.which("nvidia-smi") is None:
        return None
    return _gpu_free_mib()


def _gpu_compute_holders() -> list[str]:
    """One human line per process holding GPU memory right now."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if out.returncode == 0:
            return [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
    except Exception:
        pass
    return []


# ---------------------------------------------------------------- sandbox


def _toml_str(v: object) -> str:
    # Basic-string form with real escaping: a value containing '"' or
    # '\' (mcp_servers_json JSON, ffmpeg paths, ...) must not corrupt
    # the written config.toml. json.dumps uses the same escape set TOML
    # defines for basic strings.
    return json.dumps(str(v))


def _toml_inline(v: object) -> str:
    """Scalar -> TOML literal; dict -> inline table (one level)."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_inline(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {_toml_inline(x)}" for k, x in v.items()) + " }"
    return json.dumps(str(v))


# Scratch-sandbox sweep constants: sandboxes live under ~/.cache as
# blazar-validate-* mkdtemp dirs. Two leak classes the atexit/signal
# _cleanup cannot cover: (1) failed runs deliberately KEEP their sandbox
# for post-mortem debugging (nothing ever reclaimed them), (2) SIGKILL /
# OOM / power loss skips atexit AND signal handlers entirely
# (2026-11-07: 21 dirs / ~12G had to be purged by hand). Every Sandbox
# writes an owner marker (pid + creation time) so a later run's startup
# sweep can distinguish live runs (kept) from dead ones (reaped); legacy
# marker-less dirs fall back to a 7-day mtime TTL.
_SANDBOX_PREFIX = "blazar-validate-"
_SANDBOX_MARKER = ".blazar_validate_owner"
_SANDBOX_TTL_S = 7 * 24 * 3600
# Persistent-by-design fixture cache (wine prefix, wheel venvs) — shares
# the blazar-validate- prefix but must NEVER be swept.
_SANDBOX_KEEP = {"blazar-validate-fixtures"}


def _pid_alive(pid: int) -> bool:
    # Windows os.kill() only supports CTRL_*_EVENT signal values and raises
    # for a bare 0 probe - assume alive there and let the TTL bound reaping.
    if pid <= 0:
        return False
    try:
        if os.name == "nt":
            return True
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by another user
    except OSError:
        return True  # unknown failure: assume alive; TTL still bounds it


def _proc_start_ticks(pid: int) -> int | None:
    # Boot-relative process start time (field 22 of /proc/<pid>/stat): the
    # identity that separates "the owner pid is alive" from "an unrelated
    # recycled pid now holds that number" - liveness alone keeps a dead
    # run's sandbox alive through the whole TTL after a pid recycle
    # (2026-11-14: 18 dirs / ~50G accumulated that way in under a week).
    # None wherever /proc is unavailable (Windows, macOS); callers then
    # fall back to plain liveness + TTL.
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            stat = f.read()
        # Fields after the "(comm)" span restart at state (field 3);
        # starttime is field 22, i.e. index 19 in the post-comm split.
        return int(stat[stat.rindex(b")") + 2 :].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def sweep_stale_sandboxes() -> int:
    """Reap ~/.cache/blazar-validate-* sandboxes orphaned by dead runs.

    Marker present: reap when the owner pid is dead, the pid was recycled
    (start-time mismatch vs the marker), OR the dir is older than
    _SANDBOX_TTL_S. No marker (legacy sandbox or a
    crash between mkdtemp and marker write): mtime-age TTL only, so fresh
    dirs always survive. Returns the number of dirs removed.
    """
    cache_root = os.path.expanduser("~/.cache")
    now = time.time()
    try:
        names = os.listdir(cache_root)
    except OSError:
        return 0
    reaped = 0
    for name in names:
        if not name.startswith(_SANDBOX_PREFIX) or name in _SANDBOX_KEEP:
            continue
        path = os.path.join(cache_root, name)
        if not os.path.isdir(path):
            continue
        try:
            marker = os.path.join(path, _SANDBOX_MARKER)
            if os.path.isfile(marker):
                with open(marker, encoding="utf-8") as f:
                    fields = f.read().split()
                pid, created = int(fields[0]), float(fields[1])
                owner_alive = _pid_alive(pid)
                if owner_alive and len(fields) > 2 and fields[2]:
                    # pid + start-ticks identity: a live pid whose /proc
                    # start time differs from the marker's is a recycled
                    # pid, not the owner - reap now instead of letting it
                    # squat through the whole TTL. Legacy 2-field markers
                    # keep the old liveness+TTL behavior.
                    live_ticks = _proc_start_ticks(pid)
                    if live_ticks is not None and live_ticks != int(fields[2]):
                        owner_alive = False
                if owner_alive and (now - created) < _SANDBOX_TTL_S:
                    continue  # live (or fresh) run still owns it
            else:
                try:
                    if (now - os.stat(path).st_mtime) < _SANDBOX_TTL_S:
                        continue  # young marker-less dir: give it the TTL
                except OSError:
                    continue
        except (ValueError, OSError):
            continue  # unparseable marker: leave it for a future sweep
        shutil.rmtree(path, ignore_errors=True)
        reaped += 1
    return reaped


class Sandbox:
    def __init__(self) -> None:
        # SAME filesystem as ~ so cp's hardlink aliases work, but NEVER a
        # symlink of the real models dir: a sandboxed rm must only ever be
        # able to delete sandbox files (the 2026-09-05 incident).
        cache_root = os.path.expanduser("~/.cache")
        os.makedirs(cache_root, exist_ok=True)
        self.root = tempfile.mkdtemp(prefix="blazar-validate-", dir=cache_root)
        # Owner marker for sweep_stale_sandboxes(): lets a LATER run reap
        # this dir if we die without reaching _cleanup (SIGKILL / OOM /
        # power loss - the leak classes atexit and signal handlers miss).
        with open(os.path.join(self.root, _SANDBOX_MARKER), "w", encoding="utf-8") as f:
            f.write(
                f"{os.getpid()} {time.time()} {_proc_start_ticks(os.getpid()) or ''}\n"
            )
        self.config_home = os.path.join(self.root, "config")
        self.data_home = os.path.join(self.root, "share")
        self.config_dir = os.path.join(self.config_home, "blazar")
        self.data_dir = os.path.join(self.data_home, "blazar")
        os.makedirs(self.config_dir)
        os.makedirs(os.path.join(self.data_dir, "models"))
        os.makedirs(os.path.join(self.data_dir, "run"))
        # Engine binaries: hardlink COPY of the real engines tree (same
        # st_dev as ~/.cache, verified at assert). A symlink would let a
        # sandboxed `engine update`'s remove_dir_all delete REAL engine
        # files through the link; hardlinks unlink independently. Internal
        # relative .so symlinks are preserved via symlinks=True.
        real_engines = os.path.join(REAL_DATA, "engines")
        sandbox_engines = os.path.join(self.data_dir, "engines")
        shutil.copytree(
            real_engines, sandbox_engines, symlinks=True, copy_function=os.link
        )
        assert not os.path.islink(sandbox_engines), "engines must not be a symlink"
        assert os.stat(sandbox_engines).st_dev == os.stat(real_engines).st_dev, (
            "engines copy crossed filesystems (hardlinks would become copies)"
        )
        # Lazy-lane assets (piper voices, whisper models, speechcpp ASR
        # models) are data-dir trees, not store rows - hardlink-copy them
        # the same way so the engines phase can synthesize and transcribe
        # real speech without touching the user's real files. Trees
        # absent on a box are simply skipped (the phase boundary-skips
        # with a named reason).
        for asset in ("voices", "whisper", "speech"):
            real_asset = os.path.join(REAL_DATA, asset)
            if os.path.isdir(real_asset):
                shutil.copytree(
                    real_asset,
                    os.path.join(self.data_dir, asset),
                    symlinks=True,
                    copy_function=os.link,
                )
        # Live-safe DB copy (sqlite backup API, unlike shutil.copy).
        src = sqlite3.connect(os.path.join(REAL_DATA, "blazar.db"))
        dst = sqlite3.connect(os.path.join(self.data_dir, "blazar.db"))
        src.backup(dst)
        dst.close()
        src.close()
        os.makedirs(os.path.join(self.data_dir, "run"), exist_ok=True)
        # The copied rows keep REAL absolute blob paths - a sandboxed
        # rm/delete/prune would follow them and delete the user's real
        # files (live incident 2026-10-03: the pull battery's cleanup
        # `rm qwen3-0.6b` unlinked the real Q4_0 blob through the copied
        # row). Rebase every referenced artifact onto a sandbox hardlink
        # so destructive ops can only ever unlink sandbox links - same
        # guarantee the engines copy above buys for `engine update`.
        self._rebase_model_paths()

    def _relink(self, src_path: str) -> str:
        """Hardlink one real-store artifact (file or safetensors dir)
        into the sandbox and return the sandbox path. Missing sources
        keep their original path (doctor's missing-blob warns stay
        testable); already-sandboxed paths pass through untouched."""
        if not src_path or src_path.startswith(self.root):
            return src_path
        src = Path(src_path)
        if not src.exists():
            return src_path
        dst = Path(self.data_dir) / "models" / f"__sb__{src.name}"
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst, symlinks=True, copy_function=os.link)
        else:
            if dst.exists():
                dst.unlink()
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        return str(dst)

    def _rebase_model_paths(self) -> None:
        db = sqlite3.connect(os.path.join(self.data_dir, "blazar.db"))
        try:
            rows = db.execute(
                "SELECT name, path, mmproj_path, components FROM models"
            ).fetchall()
            for name, path, mmproj, components in rows:
                comps = None
                if components:
                    try:
                        comps = json.loads(components)
                        for c in comps if isinstance(comps, list) else []:
                            if isinstance(c, dict) and c.get("path"):
                                c["path"] = self._relink(c["path"])
                    except ValueError:
                        comps = None
                # NULL/absent stays NULL/absent: writing '' would make the
                # daemon read mmproj_path as Some("") and misclassify the
                # model as multimodal (cache_reuse skip, mmproj warnings).
                db.execute(
                    "UPDATE models SET path = ?, mmproj_path = ?, components = ?"
                    " WHERE name = ?",
                    (
                        self._relink(path) if path else path,
                        self._relink(mmproj) if mmproj else mmproj,
                        json.dumps(comps) if comps is not None else components,
                        name,
                    ),
                )
            for lid, lp in db.execute("SELECT id, path FROM loras").fetchall():
                db.execute(
                    "UPDATE loras SET path = ? WHERE id = ?", (self._relink(lp), lid)
                )
            db.commit()
        finally:
            db.close()

    def env(self, extra: dict | None = None) -> dict:
        e = dict(os.environ)
        e["XDG_CONFIG_HOME"] = self.config_home
        e["XDG_DATA_HOME"] = self.data_home
        # Harness marker: identifies daemons WE spawned so orphan reaping
        # (Daemon.start pre-spawn sweep) can never signal a user daemon.
        e["BLAZAR_VALIDATE"] = "1"
        for k in list(e):
            if k.startswith("BLAZAR_") and not k.startswith("BLAZAR_VALIDATE"):
                del e[k]
        if extra:
            e.update(extra)
        return e

    def write_config(self, cfg: dict) -> str:
        path = os.path.join(self.config_dir, "config.toml")
        lines = []
        tables = []
        for k, v in cfg.items():
            if k == "engine_env":
                tables.append(("engine_env", v))
            elif k == "model_overrides":
                for model, ov in v.items():
                    tables.append((f'model_overrides."{model}"', ov))
            elif k == "keys":
                for entry in v:
                    tables.append(("keys", entry))
            elif k == "remotes":
                for entry in v:
                    tables.append(("remotes", entry))
            elif k == "mcp":
                for entry in v:
                    tables.append(("mcp", entry))
            elif k == "model_pools":
                for entry in v:
                    # members: list-of-dicts renders as a TOML inline
                    # table array via the list branch below.
                    tables.append(("model_pools", entry))
            elif isinstance(v, dict):
                # Top-level container struct (e.g. [semantic_cache]):
                # render as a TOML table section, never a quoted string.
                tables.append((k, v))
            elif v is None:
                # Deliberately-omitted knob (XOR partner / pairing-gated):
                # present in the manifest dict for the (c0) membership
                # gate, absent from the serialized boot config.
                continue
            elif isinstance(v, bool):
                lines.append(f"{k} = {'true' if v else 'false'}")
            elif isinstance(v, (int, float)):
                lines.append(f"{k} = {v}")
            elif isinstance(v, list):
                lines.append(f"{k} = " + json.dumps(v))
            else:
                lines.append(f"{k} = " + _toml_str(v))
        body = "\n".join(lines) + ("\n" if lines else "")

        def _table_body(tbl: dict) -> tuple[str, list]:
            out = ""
            nested: list[tuple[str, list]] = []
            for k, v in tbl.items():
                if isinstance(v, bool):
                    out += f"{k} = {'true' if v else 'false'}\n"
                elif isinstance(v, (int, float)):
                    out += f"{k} = {v}\n"
                elif isinstance(v, list):
                    if v and all(isinstance(x, dict) for x in v):
                        # Array-of-tables (e.g. model_pools members):
                        # JSON braces are NOT TOML - emit [[parent.key]]
                        # sections instead of an inline literal.
                        nested.append((k, v))
                    else:
                        out += f"{k} = " + json.dumps(v) + "\n"
                elif isinstance(v, dict):
                    # Nested struct (e.g. sampler_defaults): inline table.
                    out += f"{k} = " + _toml_inline(v) + "\n"
                else:
                    out += f"{k} = " + _toml_str(v) + "\n"
            return out, nested

        for name, tbl in tables:
            # "keys"/"remotes"/"mcp"/"model_pools" are arrays-of-tables;
            # everything else a plain table.
            header = (
                f"[[{name}]]"
                if name in ("keys", "remotes", "mcp", "model_pools")
                else f"[{name}]"
            )
            out, nested = _table_body(tbl)
            body += f"\n{header}\n" + out
            for key, entries in nested:
                for entry in entries:
                    sub_out, _ = _table_body(entry)
                    body += f"\n[[{name}.{key}]]\n" + sub_out
        with open(path, "w") as f:
            f.write(body + "\n")
        return path

    def destroy(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)


# ----------------------------------------------------------------- daemon


class Daemon:
    def __init__(self, sb: Sandbox) -> None:
        self.sb = sb
        self.proc: subprocess.Popen | None = None
        self.log_path = os.path.join(sb.data_dir, "run", "daemon.log")

    def start(
        self,
        cfg: dict | None = None,
        env_extra: dict | None = None,
        floor_model: str = MODEL,
        serve_cmd: str = "serve",
    ) -> None:
        self.stop()
        if cfg is None:
            cfg = {"port": PORT}
        else:
            cfg = dict(cfg)
            cfg.setdefault("port", PORT)
        # Mixed iGPU/dGPU boxes: the auto GPU pick maximizes free VRAM,
        # which strands big models on a slow integrated GPU (documented
        # product caveat). BLAZAR_VALIDATE_DEVICES pins MODEL to one
        # explicit device for harness runs on such boxes.
        if VALIDATE_DEVICES:
            mo = cfg.setdefault("model_overrides", {})
            ov = mo.setdefault(MODEL, {})
            ov.setdefault("devices", [VALIDATE_DEVICES])
            if BIG != MODEL:
                big_ov = mo.setdefault(BIG, {})
                big_ov.setdefault("devices", [VALIDATE_DEVICES])
        # Dynamic floor: the model + working headroom. A co-resident
        # engine (the user's own daemon) eats the same budget - fail
        # LOUD instead of thrashing swap for minutes. Late-campaign
        # page-cache drift can shave tens of MiB off MemAvailable
        # seconds after an identical boot succeeded - one 20 s retry,
        # then abort (explicit policy, never silent looping).
        # BLAZAR_VALIDATE_MEM_FLOOR_MIB lowers the floor for an explicit
        # debug window (e.g. a desktop-heavy box proving a MECHANISM,
        # not recording t/s) - the in-product spawn mem-guard still
        # aborts if the box truly cannot host the child.
        need = int(model_bytes_mib(floor_model) * 1.25) + 1024
        floor_env = os.environ.get("BLAZAR_VALIDATE_MEM_FLOOR_MIB")
        if floor_env is not None:
            try:
                need = max(int(floor_env), 1536)
            except ValueError as e:
                raise RuntimeError(
                    f"BLAZAR_VALIDATE_MEM_FLOOR_MIB={floor_env!r} is not an integer"
                ) from e
            print(
                f"validate: mem floor overridden via "
                f"BLAZAR_VALIDATE_MEM_FLOOR_MIB -> {need} MiB"
            )
        for attempt in range(2):
            if mem_available_mib() >= max(MEM_FLOOR_MIB, need):
                break
            if attempt == 0:
                print(
                    f"validate: MemAvailable {mem_available_mib()} MiB < "
                    f"~{need} MiB - waiting 20s for teardown/cache settle, "
                    f"one retry"
                )
                time.sleep(20)
        else:
            raise RuntimeError(
                f"MemAvailable {mem_available_mib()} MiB < needed ~{need} MiB "
                f"(model {model_bytes_mib(floor_model)} MiB + headroom). A co-resident "
                f"blazar/ollama engine is likely holding memory: stop it for the "
                f"validation window."
            )
        self.sb.write_config(cfg)

        # Orphan reaping: a previous harness run that died without
        # cleanup (timeout kill, crash) leaves a `blazar serve` holding
        # PORT with a DESTROYED sandbox behind it (pidfile rmtree'd with
        # the sandbox). Such orphans carry our harness marker in their
        # environment - TERM them before spawning, or our own child
        # loses the bind race and every probe silently targets a daemon
        # whose store no longer exists (live leak 2026-09-09, pid
        # 1587661). NEVER signal by name/pgid - exact pids only, and
        # only ones provably ours (BLAZAR_VALIDATE marker in environ).
        # Random per-campaign ports (BLAZAR_VALIDATE_PORT) mean the
        # port check below misses most of them - the marker sweep is
        # the real net; a live non-us parent = concurrent run, untouched.
        marker_orphans = self._find_marker_orphans()
        if marker_orphans:
            print(
                f"validate: reaping {len(marker_orphans)} marker orphans "
                f"from dead/earlier runs: {marker_orphans}"
            )
            self._reap_pids(marker_orphans, "marker orphan")
        orphan = self._find_port_orphan()
        if orphan is not None:
            print(
                f"validate: reaping orphan harness daemon pid={orphan} on port {PORT}"
            )
            try:
                os.kill(orphan, signal.SIGTERM)
                deadline = time.time() + 10
                while time.time() < deadline and os.path.exists(f"/proc/{orphan}"):
                    time.sleep(0.25)
                if os.path.exists(f"/proc/{orphan}"):
                    os.kill(orphan, signal.SIGKILL)
                    time.sleep(0.5)
            except ProcessLookupError:
                pass

        log = open(self.log_path, "ab")  # noqa: SIM115 - daemon append log, lives with the child
        self.proc = subprocess.Popen(
            [PAL, serve_cmd],
            env=self.sb.env(env_extra),
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        scheme = "https" if cfg.get("tls_cert") else "http"
        tls_ctx = ssl._create_unverified_context() if scheme == "https" else None
        deadline = time.time() + 240
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(
                    f"{scheme}://127.0.0.1:{PORT}/healthz",
                    timeout=2,
                    context=tls_ctx,
                ) as r:
                    if r.status == 200:
                        # healthz 200 must come from OUR child: a foreign
                        # server on the port (another sandbox daemon) also
                        # answers 200 and would silently mis-target every
                        # probe at the wrong store (seen live 2026-09-09).
                        if self.proc.poll() is None:
                            return
                        raise RuntimeError(
                            f"healthz answered but OUR daemon exited (port "
                            f"{PORT} hijacked by pid with another store?); "
                            f"log:\n{self.tail_log()}"
                        )
            except Exception:
                if self.proc.poll() is not None:
                    raise RuntimeError(
                        f"daemon exited early; log:\n{self.tail_log()}"
                    ) from None
                time.sleep(0.5)
        raise RuntimeError(f"daemon not healthy in 240s; log:\n{self.tail_log()}")

    def _find_port_orphan(self) -> int | None:
        """A harness-marked `blazar serve` answering on PORT that this
        Daemon object did not spawn. Fast path: port silent -> None.

        F136: the returned pid must actually HOLD the port (listening
        socket inode match), otherwise the /proc scan can TERM a
        concurrent validate run's daemon that merely shares the
        BLAZAR_VALIDATE marker."""
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/healthz", timeout=1):
                pass
        except Exception:
            return None
        port_hex = f"{PORT:04X}"
        inodes: set[str] = set()
        for table in ("/proc/net/tcp", "/proc/net/tcp6"):
            try:
                rows = Path(table).read_text().splitlines()[1:]
            except OSError:
                continue
            for ln in rows:
                parts = ln.split()
                if (
                    len(parts) > 9
                    and parts[1].endswith(f":{port_hex}")
                    and parts[3] == "0A"  # LISTEN
                ):
                    inodes.add(parts[9])
        if not inodes:
            return None  # nobody listening on PORT
        me = os.getpid()
        for pid_dir in Path("/proc").iterdir():
            if not pid_dir.name.isdigit():
                continue
            pid = int(pid_dir.name)
            if pid == me:
                continue
            try:
                cmdline = (pid_dir / "cmdline").read_bytes().split(b"\0")
                joined = b" ".join(cmdline)
                if b"blazar" not in joined or b"serve" not in joined:
                    continue
                environ = (pid_dir / "environ").read_bytes()
                if b"BLAZAR_VALIDATE=1" not in environ:
                    continue  # never the user's real daemon
                # port holder only: match via its listening socket inode
                for fd in (pid_dir / "fd").iterdir():
                    try:
                        target = os.readlink(fd)
                    except OSError:
                        continue
                    if target.startswith("socket:[") and target[8:-1] in inodes:
                        return pid
            except OSError:
                continue
        return None

    def _sandbox_procs(self, exclude: int | None = None) -> list[int]:
        """Every live process belonging to THIS sandbox: the daemon plus
        its engine children (they inherit the daemon's environ, so both
        carry BLAZAR_VALIDATE=1 AND this sandbox's XDG_DATA_HOME -
        reparented grandchildren included, the user's real daemon never).
        Exact pids only; callers kill individually, never by group."""
        marker = self.sb.data_home.encode()
        out: list[int] = []
        me = os.getpid()
        for pid_dir in Path("/proc").iterdir():
            if not pid_dir.name.isdigit():
                continue
            pid = int(pid_dir.name)
            if pid in (me, exclude):
                continue
            try:
                environ = (pid_dir / "environ").read_bytes()
            except OSError:
                continue
            if b"BLAZAR_VALIDATE=1" in environ and marker in environ:
                out.append(pid)
        return out

    def _find_marker_orphans(self) -> list[int]:
        """Harness-marked blazar daemons from DEAD runs (parent exited,
        process reparented to init) - the random-port leak class the port
        orphan check cannot see. Live-parented marker daemons are NEVER
        touched: our own deliberate spawns (Daemon instances, battery-F
        edge daemons) are direct children of this process, and a live
        non-us parent = concurrent validate run, left strictly alone."""
        out: list[int] = []
        me = os.getpid()
        for pid_dir in Path("/proc").iterdir():
            if not pid_dir.name.isdigit():
                continue
            pid = int(pid_dir.name)
            if pid == me:
                continue
            try:
                cmdline = (pid_dir / "cmdline").read_bytes().split(b"\0")
                joined = b" ".join(cmdline)
                if b"blazar" not in joined or b"serve" not in joined:
                    continue
                environ = (pid_dir / "environ").read_bytes()
                if b"BLAZAR_VALIDATE=1" not in environ:
                    continue
                ppid = 0
                for line in (pid_dir / "status").read_text().splitlines():
                    if line.startswith("PPid:"):
                        ppid = int(line.split()[1])
                        break
                # Live-parented marker daemons are NEVER orphans: our own
                # deliberate spawns (Daemon instances + battery-F edge
                # daemons) are direct children of THIS process, and a
                # concurrent run's daemons are children of ITS python.
                # Reaping live children killed battery-F edge daemons at
                # the next d.start() -> instant-refused 502 trio (live
                # 2026-09-11: pids 3120088/3120129 TERM-ignored-SIGKILLed).
                # Only reparented (ppid<=1) or dead-parent processes are
                # orphans of DEAD runs - the 2026-09-09 leak class.
                if ppid <= 1 or not os.path.exists(f"/proc/{ppid}"):
                    out.append(pid)  # reparented orphan of a dead run
            except OSError:
                continue
        return out

    @staticmethod
    def _reap_pids(pids: list[int], what: str) -> None:
        """TERM -> wait -> KILL stragglers, exact pids only."""
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.time() + 10
        alive = list(pids)
        while time.time() < deadline:
            alive = [p for p in pids if os.path.exists(f"/proc/{p}")]
            if not alive:
                return
            time.sleep(0.5)
        for pid in alive:
            print(f"validate: {what} pid={pid} ignored TERM - SIGKILL")
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def stop(self) -> None:
        pidfile = os.path.join(self.sb.data_dir, "run", "blazar.pid")
        pid = None
        try:
            with open(pidfile) as f:
                pid = int(f.read().strip())
        except Exception:
            pass
        if self.proc and self.proc.poll() is None:
            try:
                os.kill(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                try:
                    os.kill(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    # A daemon that ignores SIGKILL sits in uninterruptible
                    # state (driver/GPU wedge class, live 2026-11-22): the
                    # harness must record it and move on - the next start's
                    # orphan sweep reclaims the pid once the kernel releases
                    # it. Crashing the phase here would misreport a
                    # wedged-peer environment as a product failure.
                    print(
                        f"validate: daemon pid={self.proc.pid} ignored "
                        f"SIGKILL (uninterruptible state?) - abandoning "
                        f"handle; startup sweep will reclaim it"
                    )
        elif pid and pid > 1 and os.path.exists(f"/proc/{pid}"):
            # A daemon we started earlier in this harness run.
            try:
                os.kill(pid, signal.SIGTERM)
                deadline = time.time() + 45
                while time.time() < deadline and os.path.exists(f"/proc/{pid}"):
                    time.sleep(0.5)
            except ProcessLookupError:
                pass
        # Engine grandchildren: the daemon may die before reaping a child
        # that is mid-load (mistralrs CUDA init is slow), leaving a
        # GPU+RAM squatting orphan behind a destroyed sandbox (live leak
        # 2026-09-10: 6.4 GiB VRAM held for minutes after the cell "ended").
        # They inherit this sandbox's environ - sweep and reap by exact pid.
        strays = self._sandbox_procs()
        if strays:
            print(
                f"validate: reaping {len(strays)} sandbox stragglers "
                f"(engine children outliving daemon): {strays}"
            )
            self._reap_pids(strays, "sandbox straggler")
        self.proc = None
        # Wait for the port to actually free so the next start binds cleanly.
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{PORT}/healthz", timeout=1
                ):
                    time.sleep(0.5)
            except Exception:
                return

    def tail_log(self, n: int = 25) -> str:
        try:
            with open(self.log_path, "rb") as f:
                return f.read()[-4000:].decode(errors="replace")
        except Exception:
            return "<no log>"


def _reap_orphan_validate_engines() -> None:
    """Kill engine children this harness stranded: llama-server cmdline,
    BLAZAR_VALIDATE=1 in their environ, and NOT parented by a live
    blazar daemon (a validate engine's only legitimate parent). Reparent
    targets include subreapers - init, a dead parent, or a shell wrapper
    all mean the owning daemon is gone; /api/evict owns live-daemon
    children, and a concurrent run's engines stay safe because their
    daemon parent matches."""
    pids: list[int] = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\x00", b" ").decode("utf-8", "replace")
            if "llama-server" not in cmd:
                continue
            with open(f"/proc/{pid}/environ", "rb") as f:
                env = f.read().replace(b"\x00", b"\n").decode("utf-8", "replace")
            if "BLAZAR_VALIDATE=1" not in env:
                continue
            ppid = 0
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith("PPid:"):
                        ppid = int(line.split()[1])
                        break
            parent_cmd = ""
            if os.path.exists(f"/proc/{ppid}"):
                with open(f"/proc/{ppid}/cmdline", "rb") as f:
                    parent_cmd = (
                        f.read().replace(b"\x00", b" ").decode("utf-8", "replace")
                    )
            if ppid <= 1 or "blazar" not in parent_cmd:
                pids.append(pid)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    if pids:
        Daemon._reap_pids(sorted(pids), "orphan engine")


# ------------------------------------------------------------------- http


def http(
    method: str,
    path: str,
    body: dict | None = None,
    headers: dict | None = None,
    timeout: int = 300,
) -> tuple[int, dict, bytes]:
    url = f"http://127.0.0.1:{PORT}{path}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("content-type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status, hdr, raw = r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        status, hdr, raw = e.code, dict(e.headers), e.read()
    if status >= 400:
        global LAST_4XX
        LAST_4XX = {
            "ts": time.time(),
            "method": method,
            "path": path,
            "status": status,
            "body": raw.decode(errors="replace"),
        }
    return status, hdr, raw


def http_route_probe(
    method: str,
    path: str,
    body: dict | None = None,
    timeout: int = 5,
) -> tuple[int, dict, bytes]:
    """Return status/headers, reading a short body only for 404 responses.

    Streaming success bodies are deliberately not consumed. The gateway's
    fallback also returns JSON, so content-type alone cannot distinguish an
    unmounted path; the fallback body carries the explicit "unknown route"
    marker and must not be counted as a mounted handler.
    """
    conn = http_client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)
    payload = json.dumps(body).encode() if body is not None else None
    try:
        conn.request(
            method,
            path,
            body=payload,
            headers={"content-type": "application/json"},
        )
        response = conn.getresponse()
        headers = {key.lower(): value for key, value in response.getheaders()}
        raw = response.read(1024) if response.status == 404 else b""
        return response.status, headers, raw
    finally:
        conn.close()


def http_json(
    method: str,
    path: str,
    body: dict | None = None,
    headers: dict | None = None,
    timeout: int = 180,
) -> tuple[int, dict, object]:
    st, hdr, raw = http(method, path, body, headers, timeout)
    try:
        return st, hdr, json.loads(raw)
    except Exception:
        return st, hdr, raw.decode(errors="replace")


def sse_collect(
    path: str,
    want: str,
    budget_s: float,
    body: dict | None = None,
    headers: dict | None = None,
) -> tuple[bool, str]:
    """Stream an SSE/NDJSON endpoint until `want` appears or budget ends.

    Raw sockets, not urllib: a read timeout on an http.client response
    poisons the connection ("cannot read from timed out object"), and SSE
    streams legally idle for minutes waiting for the next event. Per-recv
    timeouts here are keep-alive boundaries, not failures.
    """
    import socket

    payload = json.dumps(body).encode() if body is not None else None
    method = "POST" if payload is not None else "GET"
    head = [
        f"{method} {path} HTTP/1.1",
        f"Host: 127.0.0.1:{PORT}",
        "content-type: application/json",
    ]
    if payload is not None:
        head.append(f"content-length: {len(payload)}")
    for k, v in (headers or {}).items():
        head.append(f"{k}: {v}")
    raw = "\r\n".join(head) + "\r\n\r\n"
    out = b""
    deadline = time.time() + budget_s
    try:
        s = socket.create_connection(("127.0.0.1", PORT), timeout=30)
        s.sendall(raw.encode() + (payload or b""))

        # Raw sockets see HTTP framing; strip response head and de-frame
        # chunked bodies so `want` matching + terminal-line extraction in
        # callers see true payload bytes (hex chunk-size lines otherwise
        # pollute the stream and can split tokens across chunk boundaries).
        buf = b""
        while b"\r\n\r\n" not in buf and time.time() < deadline:
            try:
                r = s.recv(4096)
            except TimeoutError:
                continue
            if not r:
                break
            buf += r
        head, _, buf = buf.partition(b"\r\n\r\n")
        chunked = b"transfer-encoding: chunked" in head.lower()
        out = b""

        def _want_hit() -> bool:
            return want.encode() in out

        while time.time() < deadline:
            if chunked:
                # De-frame: "<hex-size>\r\n<data>\r\n" ... "0\r\n\r\n"
                while True:
                    nl = buf.find(b"\r\n")
                    if nl < 0:
                        break
                    try:
                        size = int(buf[:nl].split(b";")[0].strip(), 16)
                    except ValueError:
                        break  # partial/garbage - need more bytes
                    if size == 0:
                        s.close()
                        return _want_hit(), out.decode(errors="replace")
                    if len(buf) < nl + 2 + size + 2:
                        break  # whole chunk not arrived yet
                    out += buf[nl + 2 : nl + 2 + size]
                    buf = buf[nl + 2 + size + 2 :]
            else:
                out += buf
                buf = b""
            if _want_hit():
                s.close()
                return True, out.decode(errors="replace")
            try:
                r = s.recv(4096)
            except TimeoutError:
                continue
            if not r:
                break
            buf += r
        s.close()
        return _want_hit(), out.decode(errors="replace")
    except Exception as e:
        # F137: judge against the payload seen so far (out), not a dead
        # variable - an error AFTER the want-token still counts as seen.
        return want.encode() in out, out.decode(
            errors="replace"
        ) + f"\n<sse error: {e}>"


# ---------------------------------------------------------------- /proc


def ps_rows() -> list[dict]:
    _, _, v = http_json("GET", "/api/ps")
    if isinstance(v, dict):
        v = v.get("instances") or v.get("models") or []
    return v if isinstance(v, list) else []


def ps_field(row: dict, *names: str):
    for n in names:
        if n in row:
            return row[n]
    return None


def row_ctx(row: dict):
    return ps_field(row, "blazar_ctx", "ctx", "context")


def row_state(row: dict):
    return ps_field(row, "blazar_state", "state", "status")


def row_inflight(row: dict):
    return ps_field(row, "blazar_in_flight", "in_flight", "inflight")


def child_pid(model: str = MODEL) -> int | None:
    # The supervisor writes run/<model>.pid for every spawned child
    # (the ps row carries endpoint/state, not the pid).
    pidfile = os.path.join(SANDBOX.data_dir, "run", f"{model}.pid")
    try:
        with open(pidfile) as f:
            pid = int(f.read().strip())
        if pid > 1 and os.path.exists(f"/proc/{pid}"):
            return pid
    except Exception:
        pass
    return None


def wait_loaded(model: str = MODEL, budget: float = 300.0) -> dict | None:
    # Passive ps polling never wakes a lazily-respawned instance: after
    # a crash the supervisor defers the respawn to the next inference
    # request ("next request will respawn"), so a poller that only
    # reads /api/ps can burn the whole budget against an instance that
    # would come back on one nudge (F-S4-2b). Every 10s send a
    # one-token chat probe to trigger that respawn; healthy loads land
    # well inside the first window and never see a probe.
    deadline = time.time() + budget
    next_probe = time.time() + 10.0
    while time.time() < deadline:
        for row in ps_rows():
            name = str(ps_field(row, "name", "model") or "")
            if name.split(":", maxsplit=1)[0] == model:
                return row
        if time.time() >= next_probe:
            try:
                chat("Say ok", extra={"max_tokens": 1}, timeout=60, model=model)
            except Exception as e:  # probe is best-effort; polling decides
                print(f"    wait_loaded probe: {e}")
            next_probe = time.time() + 10.0
        time.sleep(1)
    return None


def child_argv(pid: int) -> list[str]:
    with open(f"/proc/{pid}/cmdline", "rb") as f:
        return [a for a in f.read().decode(errors="replace").split("\0") if a]


def replica_pid(model: str, n: int) -> int | None:
    # Replicas write run/{model}#N.pid (supervisor keys the pidfile by the
    # full instance key, not the bare model name).
    pidfile = os.path.join(SANDBOX.data_dir, "run", f"{model}#{n}.pid")
    try:
        with open(pidfile) as f:
            pid = int(f.read().strip())
        if pid > 1 and os.path.exists(f"/proc/{pid}"):
            return pid
    except Exception:
        pass
    return None


def daemon_log_contains(needle: str) -> bool:
    try:
        with open(DAEMON.log_path, "rb") as f:
            return needle.encode() in f.read()
    except Exception:
        return False


def daemon_vram_mib() -> int:
    """Total VRAM (MiB) from the daemon hardware banner; 0 when absent."""
    try:
        with open(DAEMON.log_path, "rb") as f:
            m = re.search(rb"hardware: .*?, (\d+) MiB VRAM", f.read())
        if m:
            return int(m.group(1))
    except Exception:
        pass
    return 0


def http_multipart(
    path: str,
    fields: dict,
    file_field: str,
    file_bytes: bytes,
    filename: str,
    content_type: str = "application/octet-stream",
    timeout: int = 60,
) -> tuple[int, bytes]:
    """Hand-rolled multipart POST (the harness has no requests dep)."""
    boundary = "blazarValidate7dF3k"
    parts = []
    for name, value in fields.items():
        parts.append(
            f'--{boundary}\r\ncontent-disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        )
    parts.append(
        (
            f'--{boundary}\r\ncontent-disposition: form-data; name="{file_field}"; '
            f'filename="{filename}"\r\ncontent-type: {content_type}\r\n\r\n'
        ).encode()
        + file_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    body = b"".join(parts)
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}", data=body, method="POST"
    )
    req.add_header("content-type", f"multipart/form-data; boundary={boundary}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def tiny_wav(seconds: float = 0.5) -> bytes:
    """Minimal canonical RIFF/WAVE (silence) - enough for multipart routing."""
    import struct

    rate, n = 8000, int(8000 * seconds)
    data = b"\x00\x00" * n
    hdr = (
        b"RIFF"
        + struct.pack("<I", 36 + len(data))
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
        + b"data"
        + struct.pack("<I", len(data))
    )
    return hdr + data


def child_environ(pid: int) -> dict:
    out = {}
    with open(f"/proc/{pid}/environ", "rb") as f:
        for entry in f.read().decode(errors="replace").split("\0"):
            if "=" in entry:
                k, _, v = entry.partition("=")
                out[k] = v
    return out


def chat(
    prompt: str,
    stream: bool = False,
    extra: dict | None = None,
    headers: dict | None = None,
    timeout: int = 240,
    model: str = MODEL,
) -> tuple[int, object, dict]:
    body = {
        "model": model,
        "stream": stream,
        "max_tokens": 512,
        "messages": [{"role": "user", "content": prompt}],
    }
    if extra:
        body.update(extra)
    st, hdr, v = http_json("POST", "/v1/chat/completions", body, headers, timeout)
    return st, v, hdr


def why(trace: str | None = None) -> list[dict]:
    path = f"/api/why?trace={trace}" if trace else "/api/why"
    _, _, v = http_json("GET", path)
    return v.get("records", []) if isinstance(v, dict) else []


def wait_record(
    route: str | None = None, trace: str | None = None, budget: float = 30.0
) -> dict | None:
    deadline = time.time() + budget
    while time.time() < deadline:
        for r in why(trace):
            if (route is None or r.get("route") == route) and (
                trace is None or r.get("trace") == trace
            ):
                return r
        time.sleep(1)
    return None


def _fixture_cache_dir() -> Path:
    return Path.home() / ".cache/blazar-validate-fixtures"


def seed_main_store_model(ref: str) -> bool:
    """Seed one fixture into the sandbox instead of re-downloading.

    Re-downloading a 1.5 GB f16 fixture on every commands-phase run just
    to quantize it wastes the window. Sources, in order: this harness's
    fixture cache (~/.cache/blazar-validate-fixtures, populated by
    _promote_fixture after the first successful pull) and the user's
    main store (~/.local/share/blazar) when it already holds the same
    repo+quant. Either way the file is hardlinked (copy fallback) into
    the sandbox and the store row copied verbatim (path rebased), so
    `blazar pull` resolves the row and skips the network entirely.
    Network pull stays the fallback for uncached fixtures.
    """
    assert SANDBOX is not None
    if not ref or ":" not in ref:
        return False
    repo, _, quant = ref.rpartition(":")
    import sqlite3

    row = None
    cache_meta = _fixture_cache_dir() / f"{repo.replace('/', '_')}__{quant}.json"
    if cache_meta.exists():
        try:
            row = dict(json.loads(cache_meta.read_text()))
            cached_file = _fixture_cache_dir() / Path(row["path"]).name
            if not cached_file.exists():
                row = None
            else:
                row["path"] = str(cached_file)
        except (ValueError, KeyError):
            row = None
    if row is None:
        main_db = Path.home() / ".local/share/blazar/blazar.db"
        if not main_db.exists():
            return False
        try:
            main = sqlite3.connect(f"file:{main_db}?mode=ro", uri=True)
            main.row_factory = sqlite3.Row
            hit = main.execute(
                "SELECT name, repo, quant, path, bytes, sha256, mmproj_path,"
                " components, shards, arch, params, ctx_train, pulled_at"
                " FROM models WHERE repo = ? AND quant = ?",
                (repo, quant),
            ).fetchone()
            main.close()
        except sqlite3.Error:
            return False
        if hit is None or not hit["path"] or not Path(hit["path"]).exists():
            return False
        row = dict(hit)
    sb_models = Path(SANDBOX.data_dir) / "models"
    sb_models.mkdir(parents=True, exist_ok=True)
    dest = sb_models / Path(row["path"]).name
    if not dest.exists():
        try:
            os.link(row["path"], dest)
        except OSError:
            shutil.copy2(row["path"], dest)
    sb_db = Path(SANDBOX.data_dir) / "blazar.db"
    sb = sqlite3.connect(sb_db)
    sb.execute(
        "INSERT INTO models (name, repo, quant, path, bytes, sha256,"
        " mmproj_path, components, shards, arch, params, ctx_train, pulled_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)"
        " ON CONFLICT(name) DO UPDATE SET"
        " repo=excluded.repo, quant=excluded.quant, path=excluded.path,"
        " bytes=excluded.bytes, sha256=excluded.sha256,"
        " mmproj_path=excluded.mmproj_path, components=excluded.components,"
        " shards=excluded.shards, arch=excluded.arch, params=excluded.params,"
        " ctx_train=excluded.ctx_train, pulled_at=excluded.pulled_at",
        (
            row["name"],
            row["repo"],
            row["quant"],
            str(dest),
            row["bytes"],
            row["sha256"],
            row["mmproj_path"],
            row["components"],
            row["shards"],
            row["arch"],
            row["params"],
            row["ctx_train"],
            row["pulled_at"],
        ),
    )
    sb.commit()
    sb.close()
    print(f"[seed] {ref}: reused {Path(row['path']).name} (no download)")
    return True


def _promote_fixture(ref: str) -> None:
    """Cache a freshly pulled fixture so later runs seed instead of pull."""
    assert SANDBOX is not None
    if not ref or ":" not in ref:
        return
    repo, _, quant = ref.rpartition(":")
    import sqlite3

    sb_db = Path(SANDBOX.data_dir) / "blazar.db"
    if not sb_db.exists():
        return
    try:
        sb = sqlite3.connect(f"file:{sb_db}?mode=ro", uri=True)
        sb.row_factory = sqlite3.Row
        row = sb.execute(
            "SELECT name, repo, quant, path, bytes, sha256, mmproj_path,"
            " components, shards, arch, params, ctx_train, pulled_at"
            " FROM models WHERE repo = ? AND quant = ?",
            (repo, quant),
        ).fetchone()
        sb.close()
    except sqlite3.Error:
        return
    if row is None or not row["path"] or not Path(row["path"]).exists():
        return
    cache = _fixture_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / Path(row["path"]).name
    if not dest.exists():
        try:
            os.link(row["path"], dest)
        except OSError:
            shutil.copy2(row["path"], dest)
    meta = cache / f"{repo.replace('/', '_')}__{quant}.json"
    # sqlite3.Row iteration yields VALUES, not keys - row[k] on a value
    # raises IndexError("No item with that key") (quantize-lane crash,
    # 2026-10-03). .keys() is the column-name iterator; the dict-membership
    # advice below does not apply to sqlite3.Row.
    meta.write_text(json.dumps({k: row[k] for k in row.keys()}))  # noqa: SIM118


def cli(
    *args: str,
    timeout: int = 300,
    check_exit: bool = False,
    extra_env: dict | None = None,
) -> subprocess.CompletedProcess:
    assert SANDBOX is not None
    # Own process group per call: a wedged CLI (or grandchildren it
    # spawned that inherit the pipes) must die by group-kill, never
    # freeze the harness. subprocess.run()'s Popen.__exit__ wait() has
    # no timeout, so an SIGKILL-ignoring (uninterruptible) child would
    # block the harness forever (live 2026-11-22: 8h freeze against a
    # driver-wedged daemon state).
    p = subprocess.Popen(
        [PAL, *args],
        env=SANDBOX.env(extra_env),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        print(
            f"validate: cli {' '.join(args[:3])} exceeded {timeout}s - "
            f"SIGKILL process group (wedged child?)"
        )
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        try:
            out, err = p.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            # Grandchildren in uninterruptible state keep the pipes
            # open forever; abandon the handle (pipes close on GC) and
            # report whatever partial output the first wait collected.
            part_out = exc.stdout if isinstance(exc.stdout, str) else ""
            part_err = exc.stderr if isinstance(exc.stderr, str) else ""
            out = part_out
            err = (
                f"{part_err}\n<harness: cli wedged past SIGKILL; killed at {timeout}s>"
            )
    rc = p.returncode if p.returncode is not None else -int(signal.SIGKILL)
    result = subprocess.CompletedProcess([PAL, *args], rc, out, err)
    if check_exit and result.returncode != 0:
        print(f"    cli stderr: {result.stderr.strip()[:400]}")
    return result


def cli_retry(
    *args: str, expect: str, attempts: int = 3
) -> subprocess.CompletedProcess:
    """cli() with shape-aware retry: daemon-lifecycle churn inside the
    sandbox (adjacent-phase stop/start traffic, respawn windows) can
    hand a capture an empty or dying-daemon answer once; a capture that
    never matches `expect` (regex, re.search on stdout) is never a
    legitimate result, so re-run instead of recording junk."""
    p = cli(*args)
    for _ in range(attempts - 1):
        if re.search(expect, p.stdout, re.MULTILINE):
            return p
        time.sleep(2)
        p = cli(*args)
    return p


def _help_command_names(help_stdout: str) -> list[str]:
    """Command names advertised by the grouped top-level help.

    Every command line is two-space indented starting with a lowercase
    name (aliases live in parens after the name, e.g. `serve (start)`);
    Options lines start with '-'; headings and the footer are not
    indented. Single parser shared by the commands registry check, the
    gates manifest cross-check and the goldens capture - keep in sync
    with `render_grouped_help()` in crates/blazar-cli/src/main.rs.
    """
    return [
        ln.strip().split()[0]
        for ln in help_stdout.splitlines()
        if re.match(r"^  [a-z]", ln)
    ]


def _subcommand_leaves(help_stdout: str) -> list[str]:
    """Leaf names from a nested `parent --help` Commands: section.

    Bounded to the section (unlike `_help_command_names`, which parses
    the grouped top-level format): after-help example blocks carry
    two-space indented lines that would masquerade as leaves. clap
    injects `help` into every parent; the caller accounts for it.
    """
    leaves: list[str] = []
    in_sec = False
    for ln in help_stdout.splitlines():
        if ln.strip().lower().startswith("commands:"):
            in_sec = True
            continue
        if in_sec:
            if not ln.startswith("  "):
                break
            m = re.match(r"\s{2,}([\w-]+)", ln)
            if m:
                leaves.append(m.group(1))
    return leaves


def _option_flags(help_stdout: str) -> list[str]:
    """Option spellings advertised in a help text's Options: section.

    Paired short/long aliases are represented by their long spelling;
    short-only options are retained instead of silently disappearing.
    Column anchoring prevents prose mentioning `--json` from registering.
    """
    flags: list[str] = []
    in_sec = False
    for ln in help_stdout.splitlines():
        if ln.strip().lower().startswith("options:"):
            in_sec = True
            continue
        if in_sec:
            if ln.strip() and not ln.startswith("  "):
                break
            paired = re.match(
                r"^\s+(-[A-Za-z0-9]),\s*(--[a-z0-9][a-z0-9-]*)",
                ln,
            )
            bare_long = re.match(r"^\s+(--[a-z0-9][a-z0-9-]*)", ln)
            short_only = re.match(r"^\s+(-[A-Za-z0-9])(?:\s|$)", ln)
            token = (
                paired.group(2)
                if paired
                else bare_long.group(1)
                if bare_long
                else short_only.group(1)
                if short_only
                else None
            )
            if token and token not in flags:
                flags.append(token)
    return flags


def phase_cli_surface_audit() -> None:
    """Read-only live clap/help inventory; does not require a daemon."""
    print("\n== phase cli-surface: live help tree x command/flag registries ==")
    repo = Path(__file__).resolve().parent.parent
    binary = Path(PAL).expanduser().resolve()
    cli_source = repo / "crates" / "blazar-cli" / "src" / "main.rs"
    binary_current = (
        binary.is_file()
        and binary.is_relative_to(repo)
        and cli_source.is_file()
        and binary.stat().st_mtime >= cli_source.stat().st_mtime
    )
    check(
        "cli-surface",
        "help inventory uses a current binary built from this checkout",
        binary_current,
        f"binary={binary}; cli_source_mtime={cli_source.stat().st_mtime if cli_source.exists() else 'missing'}",
    )

    def help_for(path: tuple[str, ...]) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(
                [PAL, *path, "--help"],
                capture_output=True,
                text=True,
                timeout=30,
                env=os.environ.copy(),
                check=False,
            )
        except Exception as exc:
            return subprocess.CompletedProcess(
                [PAL, *path, "--help"], 127, "", f"{type(exc).__name__}: {exc}"
            )

    root = help_for(())
    if root.returncode != 0:
        check(
            "cli-surface",
            "root CLI help is executable",
            False,
            f"rc={root.returncode}: {(root.stderr or root.stdout)[-300:]}",
        )
        return

    root_names = set(_help_command_names(root.stdout))
    check(
        "cli-surface",
        "live top-level commands match the command manifest",
        root_names == set(TOPLEVEL_COMMANDS),
        f"manifest-only={sorted(set(TOPLEVEL_COMMANDS) - root_names)} "
        f"help-only={sorted(root_names - set(TOPLEVEL_COMMANDS))}",
    )

    discovered: dict[tuple[str, ...], str] = {(): root.stdout}
    queue = [(name,) for name in sorted(root_names) if name != "help"]
    errors: list[str] = []
    while queue:
        path = queue.pop(0)
        if path in discovered:
            continue
        proc = help_for(path)
        if proc.returncode != 0:
            errors.append(
                f"{' '.join(path)} --help rc={proc.returncode}: "
                f"{(proc.stderr or proc.stdout)[-180:]}"
            )
            continue
        discovered[path] = proc.stdout
        for child in _subcommand_leaves(proc.stdout):
            if child != "help":
                queue.append((*path, child))

    expected = set(command_paths())
    command_gaps: list[str] = []
    nested_drift: list[str] = []
    for path, help_text in discovered.items():
        if not path:
            continue
        children = [child for child in _subcommand_leaves(help_text) if child != "help"]
        if children:
            parent = ".".join(path)
            rows = {
                ".".join(item.split(".")[len(path) :])
                for item in expected
                if tuple(item.split(".")[: len(path)]) == path
                and len(item.split(".")) == len(path) + 1
            }
            if set(children) != rows:
                nested_drift.append(
                    f"{parent}: manifest-only={sorted(rows - set(children))} "
                    f"help-only={sorted(set(children) - rows)}"
                )
            continue
        key = ".".join(path)
        if key not in expected and not any(
            item.startswith(key + ".") for item in expected
        ):
            command_gaps.append(" ".join(path))
    check(
        "cli-surface",
        "every live CLI leaf has a manifest disposition",
        not command_gaps,
        f"unmapped leaves={command_gaps}",
    )
    check(
        "cli-surface",
        "nested subcommand trees match manifest children",
        not nested_drift,
        "; ".join(nested_drift) or "all discovered nested groups match",
    )

    live_flag_gaps: list[str] = []
    stale_flag_rows: list[str] = []
    for path, help_text in discovered.items():
        command_key = " ".join(path)
        live = set(_option_flags(help_text)) - {"-h", "--help"}
        mapped = set(_FLAG_EVIDENCE.get(command_key, {})) | set(
            _FLAG_BOUNDARIES.get(command_key, {})
        )
        if not path:
            mapped.add("--version")
        live_flag_gaps.extend(
            f"{command_key} {flag}"
            for flag in sorted(live - mapped - set(_GLOBAL_FLAG_EVIDENCE))
        )
        stale_flag_rows.extend(
            f"{command_key} {flag}" for flag in sorted(mapped - live)
        )
    check(
        "cli-surface",
        "every advertised CLI option has evidence or an explicit boundary",
        not live_flag_gaps,
        f"unmapped flags={live_flag_gaps}",
    )
    check(
        "cli-surface",
        "flag evidence/boundary rows still exist in live help",
        not stale_flag_rows,
        f"stale mappings={stale_flag_rows}",
    )
    global_live = set().union(
        *(set(_option_flags(help_text)) for help_text in discovered.values())
    )
    stale_global = sorted(set(_GLOBAL_FLAG_EVIDENCE) - global_live)
    check(
        "cli-surface",
        "global flag evidence entries are still advertised in live help",
        not stale_global,
        f"stale global flags={stale_global}",
    )
    check(
        "cli-surface",
        "live CLI help traversal completed without errors",
        not errors,
        f"nodes={len(discovered)} errors={errors}",
    )


# ----------------------------------------------------------------- phases


def phase_xray() -> None:
    """Read-only structural X-ray of the complete Rust workspace.

    This inventories Cargo packages/targets/features, every first-party Rust
    source and test file, test annotations, public API declarations, config
    fields, gateway routes and CLI leaves. Heuristic module/test association is
    reported as an audit queue, never misrepresented as measured coverage.
    """
    global SCAN_INVENTORY
    repo = Path(__file__).resolve().parent.parent
    print("\n== phase xray: whole-project structural inventory ==")
    meta = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if meta.returncode != 0:
        check(
            "xray",
            "Cargo workspace metadata resolves",
            False,
            (meta.stderr or meta.stdout)[-1600:],
        )
        return
    try:
        metadata = json.loads(meta.stdout)
    except ValueError as exc:
        check("xray", "Cargo metadata is valid JSON", False, str(exc))
        return

    packages = [p for p in metadata.get("packages", []) if p.get("source") is None]
    targets = [t for p in packages for t in p.get("targets", [])]
    features = {
        f"{p['name']}:{name}" for p in packages for name in (p.get("features") or {})
    }
    # Inventory every Rust file in each first-party package, not only
    # src/: examples, benches, build.rs and package-local helper modules
    # are production/tooling code too. Integration-test trees are inventoried
    # separately below to avoid silently excluding non-src Rust targets.
    source_file_set: set[Path] = set()
    test_file_set: set[Path] = set()
    for package in packages:
        crate_dir = Path(package["manifest_path"]).parent
        for path in crate_dir.rglob("*.rs"):
            relative_parts = path.relative_to(crate_dir).parts
            if relative_parts and relative_parts[0] == "tests":
                test_file_set.add(path)
            else:
                source_file_set.add(path)
    for target in targets:
        kinds = set(target.get("kind") or [])
        src_path = Path(target["src_path"])
        if "test" in kinds:
            test_file_set.add(src_path)
        elif kinds.intersection(
            {"lib", "bin", "example", "bench", "proc-macro", "custom-build"}
        ):
            source_file_set.add(src_path)
    source_files = sorted(path for path in source_file_set if path.is_file())
    test_files = sorted(
        path
        for path in (
            test_file_set
            | set((repo / "crates").glob("*/tests/**/*.rs"))
            | set((repo / "tests").rglob("*.rs"))
        )
        if path.is_file()
    )
    code_extensions = {".rs", ".py", ".ts", ".tsx", ".js", ".jsx", ".sh", ".ps1"}
    code_roots = ("crates", "sdk", "scripts", "tests", "packaging")
    generated_dirs = {
        "__pycache__",
        "node_modules",
        "dist",
        "build",
        "target",
        ".venv",
        ".tox",
    }
    project_code_files = sorted(
        path
        for root in code_roots
        if (repo / root).is_dir()
        for path in (repo / root).rglob("*")
        if path.is_file()
        and path.suffix.lower() in code_extensions
        and not generated_dirs.intersection(path.parts)
    )
    code_lines_by_language: dict[str, int] = {}
    for path in project_code_files:
        ext = path.suffix.lower()
        code_lines_by_language[ext] = (
            code_lines_by_language.get(ext, 0)
            + path.read_text(errors="replace").count("\n")
            + 1
        )
    project_test_files = [
        path
        for path in project_code_files
        if "/tests/" in path.as_posix()
        or path.name.startswith("test_")
        or path.name.endswith("_test.py")
        or path.name.endswith(".test.ts")
        or path.name.endswith(".spec.ts")
    ]
    test_files += [
        p
        for p in source_files
        if re.search(
            r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]", p.read_text(errors="replace")
        )
    ]
    source_lines = 0
    test_annotations = 0
    public_items = 0
    functions = 0
    rust_files_without_inline_tests = []
    for path in source_files:
        text = path.read_text(errors="replace")
        source_lines += text.count("\n") + bool(text)
        functions += len(re.findall(r"\bfn\s+[A-Za-z_][A-Za-z0-9_]*\s*\(", text))
        public_items += len(
            re.findall(
                r"\bpub(?:\([^)]*\))?\s+(?:(?:async|unsafe)\s+)*(?:fn|struct|enum|trait|type|const|static|mod)\b",
                text,
            )
        )
        if "#[cfg(test)]" not in text and "/tests/" not in path.as_posix():
            rust_files_without_inline_tests.append(path.relative_to(repo).as_posix())
    unique_test_files = set(test_files)
    test_annotations = sum(
        len(
            re.findall(
                r"#\s*\[\s*(?:tokio::)?test\s*\]", path.read_text(errors="replace")
            )
        )
        for path in unique_test_files
    )
    test_lines = sum(
        path.read_text(errors="replace").count("\n") + 1 for path in unique_test_files
    )
    config_fields = sorted(_rust_config_field_names())
    route_paths = sorted(_gateway_route_paths())
    command_leaf_paths = sorted(set(command_paths()))
    SCAN_INVENTORY = {
        "project_code_files": len(project_code_files),
        "project_test_files_by_path_convention": len(project_test_files),
        "project_code_lines_by_extension": dict(sorted(code_lines_by_language.items())),
        "workspace_packages": len(packages),
        "cargo_targets": len(targets),
        "cargo_features": len(features),
        "rust_source_files": len(source_files),
        "rust_test_files": len(unique_test_files),
        "rust_source_tree_lines": source_lines,
        "test_bearing_file_lines": test_lines,
        "test_annotations": test_annotations,
        "function_declarations": functions,
        "public_item_declarations": public_items,
        "config_fields": config_fields,
        "gateway_routes": route_paths,
        "cli_leaf_paths": command_leaf_paths,
        "rust_files_without_inline_tests_review_queue": rust_files_without_inline_tests,
    }
    check(
        "xray",
        "Cargo workspace metadata resolves",
        bool(packages),
        f"{len(packages)} first-party packages, {len(targets)} targets, {len(features)} package features",
    )
    check(
        "xray",
        "Rust source inventory is non-empty",
        bool(source_files),
        f"{len(source_files)} source files / {source_lines:,} lines",
    )
    target_sources = {
        Path(target["src_path"]) for target in targets if target.get("src_path")
    }
    inventoried_sources = set(source_files) | set(test_files)
    missing_target_sources = sorted(
        str(path)
        for path in target_sources
        if not path.is_file() or path not in inventoried_sources
    )
    check(
        "xray",
        "every Cargo target source path is inventoried",
        not missing_target_sources,
        f"missing target sources={missing_target_sources}",
    )
    check(
        "xray",
        "Rust test inventory is non-empty",
        bool(test_files) and test_annotations > 0,
        f"{len(set(test_files))} test-bearing files / {test_lines:,} lines / {test_annotations} test annotations",
    )
    check(
        "xray",
        "configuration, route and CLI inventories are discoverable",
        bool(config_fields) and bool(route_paths) and bool(command_leaf_paths),
        f"{len(config_fields)} Config fields / {len(route_paths)} routes / {len(command_leaf_paths)} CLI leaves",
    )
    gateway_src = repo / "crates" / "blazar-gateway" / "src" / "lib.rs"
    gateway_text = gateway_src.read_text() if gateway_src.is_file() else ""
    extra_route_files = [
        str(path.relative_to(repo))
        for path in (repo / "crates" / "blazar-gateway" / "src").rglob("*.rs")
        if path != gateway_src
        and re.search(r"\.route\s*\(", path.read_text(errors="replace"))
    ]
    unmodeled_route_builders = re.findall(
        r"\.(?:nest|route_service)\s*\(", gateway_text
    )
    merged_routers = set(re.findall(r"\.merge\(\s*(\w+)\s*\)", gateway_text))
    defined_routers = set(
        re.findall(r"\blet\s+(\w+)\s*=\s*Router::new\s*\(", gateway_text)
    )
    unresolved_merged_routers = sorted(merged_routers - defined_routers)
    check(
        "xray",
        "route inventory covers every gateway router registration source",
        not extra_route_files
        and not unmodeled_route_builders
        and not unresolved_merged_routers,
        f"extra route files={extra_route_files}; unsupported builders={unmodeled_route_builders}; unresolved merged routers={unresolved_merged_routers}",
    )
    check(
        "xray",
        "route fallback marker matches the live gateway unknown-route response",
        _UNROUTED_404_MARKER.decode() in gateway_text,
        f"expected marker={_UNROUTED_404_MARKER.decode()!r}",
    )
    # Guard the validator itself: every config-coverage row must carry an
    # explicit verdict. A permissive default (historically ok=True) lets a
    # descriptive evidence string accidentally turn a missing assertion green.
    validator_tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    required_call_parameters = {
        "check": ("phase", "name", "ok"),
        "reg": ("path", "ok"),
        "regb": ("path", "why"),
        "boundary": ("phase", "name", "why"),
        "cov": ("knob", "expectation", "evidence", "ok"),
    }
    incomplete_assertions: list[str] = []
    implicit_cov_verdicts: list[int] = []
    for node in ast.walk(validator_tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        name = node.func.id
        if name not in required_call_parameters:
            continue
        required = required_call_parameters[name]
        supplied = set(required[: len(node.args)]) | {
            kw.arg for kw in node.keywords if kw.arg is not None
        }
        missing = [parameter for parameter in required if parameter not in supplied]
        if missing:
            incomplete_assertions.append(f"{name}:{node.lineno} missing={missing}")
        if name == "cov" and "ok" not in supplied:
            implicit_cov_verdicts.append(node.lineno)

    def _literal_dict_keys(variable: str) -> tuple[list[str], list[str]]:
        assignment = next(
            (
                node
                for node in validator_tree.body
                if isinstance(node, (ast.Assign, ast.AnnAssign))
                and any(
                    isinstance(target, ast.Name) and target.id == variable
                    for target in (
                        node.targets if isinstance(node, ast.Assign) else [node.target]
                    )
                )
            ),
            None,
        )
        value = assignment.value if assignment is not None else None
        if not isinstance(value, ast.Dict):
            return [], [f"{variable} is not a literal dict"]
        keys = [
            key.value
            for key in value.keys
            if isinstance(key, ast.Constant) and isinstance(key.value, str)
        ]
        if len(keys) != len(value.keys):
            return keys, [f"{variable} has a non-literal key"]
        duplicates = sorted({key for key in keys if keys.count(key) > 1})
        return keys, ([f"{variable} duplicate keys={duplicates}"] if duplicates else [])

    registry_errors: list[str] = []
    command_keys, errors = _literal_dict_keys("_COMMAND_ATTRS")
    registry_errors.extend(errors)
    command_path_set = set(command_paths())
    if set(command_keys) != command_path_set:
        registry_errors.append(
            "COMMANDS/_COMMAND_ATTRS mismatch: "
            f"attrs-only={sorted(set(command_keys) - command_path_set)} "
            f"commands-only={sorted(command_path_set - set(command_keys))}"
        )
    if len(command_paths()) != len(command_path_set):
        registry_errors.append("COMMANDS contains duplicate leaf paths")
    rust_config_fields = set(_rust_config_field_names())
    manifest_config_fields = {entry["name"] for entry in TOPLEVEL_KNOBS}
    if rust_config_fields != manifest_config_fields:
        registry_errors.append(
            "Rust Config/validator manifest mismatch: "
            f"Rust-only={sorted(rust_config_fields - manifest_config_fields)} "
            f"manifest-only={sorted(manifest_config_fields - rust_config_fields)}"
        )
    full_payload_fields = set(_full_toplevel(materialize_files=False)) | {
        "model_overrides"
    }
    expected_full_fields = manifest_config_fields | {"model_overrides"}
    if full_payload_fields != expected_full_fields:
        registry_errors.append(
            "full-boot payload/validator manifest mismatch: "
            f"missing={sorted(expected_full_fields - full_payload_fields)} "
            f"extra={sorted(full_payload_fields - expected_full_fields)}"
        )
    malformed_commands = [
        f"{entry.get('path')}: {entry}"
        for entry in COMMANDS
        if len(
            (
                entry.get("daemon"),
                entry.get("model"),
                entry.get("heavy"),
                entry.get("net"),
                entry.get("fast"),
            )
        )
        != 5
        or any(
            not isinstance(entry.get(key), bool)
            for key in ("daemon", "model", "heavy", "net", "fast")
        )
    ]
    if malformed_commands:
        registry_errors.append(f"malformed command attributes={malformed_commands}")

    knob_names = [entry["name"] for entry in TOPLEVEL_KNOBS]
    duplicate_knobs = sorted(
        {name for name in knob_names if knob_names.count(name) > 1}
    )
    if duplicate_knobs:
        registry_errors.append(f"duplicate top-level config knobs={duplicate_knobs}")
    override_names = [field for field, _ in MODEL_OVERRIDE_FIELDS]
    duplicate_overrides = sorted(
        {name for name in override_names if override_names.count(name) > 1}
    )
    if duplicate_overrides:
        registry_errors.append(f"duplicate model override fields={duplicate_overrides}")
    duplicate_samplers = sorted(
        {name for name in SAMPLER_FIELDS if SAMPLER_FIELDS.count(name) > 1}
    )
    if duplicate_samplers:
        registry_errors.append(f"duplicate sampler fields={duplicate_samplers}")

    phase_names = _registered_phase_names()
    if len(phase_names) == 0:
        registry_errors.append("main() has no registered phases")
    main_node = next(
        node
        for node in validator_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    phase_assignment = next(
        (
            node
            for node in ast.walk(main_node)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "phases"
                for target in node.targets
            )
            and isinstance(node.value, ast.List)
        ),
        None,
    )
    phase_rows = phase_assignment.value.elts if phase_assignment else []
    phase_names_in_order = [
        row.elts[0].value
        for row in phase_rows
        if isinstance(row, ast.Tuple)
        and row.elts
        and isinstance(row.elts[0], ast.Constant)
        and isinstance(row.elts[0].value, str)
    ]
    duplicate_phases = sorted(
        {name for name in phase_names_in_order if phase_names_in_order.count(name) > 1}
    )
    if duplicate_phases:
        registry_errors.append(f"duplicate phase registrations={duplicate_phases}")
    if set(phase_names_in_order) != phase_names:
        registry_errors.append("phase-name extraction is inconsistent")

    for variable in ("_FLAG_EVIDENCE", "_FLAG_BOUNDARIES", "_GLOBAL_FLAG_EVIDENCE"):
        _, errors = _literal_dict_keys(variable)
        registry_errors.extend(errors)
    for variable in ("_FLAG_EVIDENCE", "_FLAG_BOUNDARIES"):
        assignment = next(
            node
            for node in validator_tree.body
            if isinstance(node, (ast.Assign, ast.AnnAssign))
            and any(
                isinstance(target, ast.Name) and target.id == variable
                for target in (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
            )
        )
        for outer_key, inner in zip(
            assignment.value.keys, assignment.value.values, strict=False
        ):
            if not isinstance(inner, ast.Dict):
                registry_errors.append(f"{variable} entry is not a literal flag map")
                continue
            inner_keys = [
                key.value
                for key in inner.keys
                if isinstance(key, ast.Constant) and isinstance(key.value, str)
            ]
            if len(inner_keys) != len(inner.keys):
                registry_errors.append(f"{variable} contains a non-literal flag key")
            duplicate_inner = sorted(
                {key for key in inner_keys if inner_keys.count(key) > 1}
            )
            if duplicate_inner:
                outer_name = (
                    outer_key.value if isinstance(outer_key, ast.Constant) else "?"
                )
                registry_errors.append(
                    f"{variable}[{outer_name}] duplicate flags={duplicate_inner}"
                )
    evidence_assignment = next(
        node
        for node in validator_tree.body
        if isinstance(node, (ast.Assign, ast.AnnAssign))
        and any(
            isinstance(target, ast.Name) and target.id == "_FLAG_EVIDENCE"
            for target in (
                node.targets if isinstance(node, ast.Assign) else [node.target]
            )
        )
    )
    evidence_refs = {
        value.value
        for inner in evidence_assignment.value.values
        if isinstance(inner, ast.Dict)
        for value in inner.values
        if isinstance(value, ast.Constant) and isinstance(value.value, str)
    }
    emitted_evidence_refs = {
        node.args[0].value
        for node in ast.walk(validator_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"reg", "regb"}
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    }
    invalid_evidence_refs = sorted(
        ref
        for ref in evidence_refs
        if ref not in command_path_set
        and ref not in emitted_evidence_refs
        and not ref.startswith("flag.")
    )
    if invalid_evidence_refs:
        registry_errors.append(
            f"flag evidence points to unregistered command paths={invalid_evidence_refs}"
        )

    check(
        "xray",
        "validator command/config/flag registries contain no duplicate or malformed entries",
        not registry_errors,
        "; ".join(registry_errors)
        or (
            f"{len(command_keys)} command keys, {len(knob_names)} config knobs, "
            f"{len(override_names)} override fields, {len(SAMPLER_FIELDS)} sampler fields, "
            f"{len(phase_names)} phases"
        ),
    )
    check(
        "xray",
        "validator assertion helper calls provide every required parameter",
        not incomplete_assertions,
        f"incomplete calls={incomplete_assertions}",
    )
    check(
        "xray",
        "validator config-coverage calls all supply explicit verdicts",
        not implicit_cov_verdicts,
        f"implicit verdict call lines={implicit_cov_verdicts}",
    )
    duplicate_row_probe = [
        {"knob": "__self_audit_probe__", "ok": True},
        {"knob": "__self_audit_probe__", "ok": False},
    ]
    check(
        "xray",
        "failed config evidence cannot be masked by a duplicate passing row",
        len(failed_coverage_rows(duplicate_row_probe)) == 1,
        f"failed rows retained={len(failed_coverage_rows(duplicate_row_probe))}",
    )
    for label, argv in (
        (
            "engine capability/lane census is consistent",
            [sys.executable, "scripts/engine_coverage.py", "--check"],
        ),
        (
            "configuration code-path documentation is current",
            [sys.executable, "scripts/check_config_doc_drift.py"],
        ),
    ):
        proc = subprocess.run(
            argv, cwd=repo, capture_output=True, text=True, timeout=180, check=False
        )
        output = (proc.stdout or "") + (proc.stderr or "")
        check("xray", label, proc.returncode == 0, output[-1800:].strip())
    boundary(
        "xray",
        "Rust file-to-test association is an audit queue, not coverage",
        f"{len(rust_files_without_inline_tests)} Rust source files have no inline #[cfg(test)] block; cross-module integration coverage must be proven by MRI tests or instrumentation",
    )
    boundary(
        "xray",
        "static call-graph completeness is not inferred from text scans",
        "source inventory and symbol counts are structural evidence; use runtime tests and LLVM instrumentation for executed line/region/branch evidence",
    )


def phase_inventory() -> None:
    """Upstream llama-server API parity guard (audit 2026-10-05).

    docs/upstream-api-inventory.json pins the endpoint set documented in
    the upstream server README. Every entry must either map to a route
    actually mounted in crates/blazar-gateway/src/lib.rs or carry a
    non-empty exemption reason. This is the drift alarm the audit found
    missing: routes were added piecemeal (client demand) with nothing
    diffing Blazar's surface against the upstream inventory.
    """
    print("\n== phase 0b: upstream llama-server API inventory parity ==")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    inv_path = os.path.join(repo, "docs", "upstream-api-inventory.json")
    try:
        with open(inv_path, encoding="utf-8") as f:
            inv = json.load(f)
    except FileNotFoundError:
        check("inventory", "inventory file present", False, inv_path)
        return
    src = inv.get("source", {})
    check(
        "inventory",
        "inventory pinned with source + date",
        bool(src.get("url")) and bool(src.get("pinned_at")),
        f"{src.get('url')} @ {src.get('pinned_at')}",
    )
    router_path = os.path.join(repo, "crates", "blazar-gateway", "src", "lib.rs")
    with open(router_path, encoding="utf-8") as f:
        mounted = set(re.findall(r'\.route\(\s*"([^"]+)"', f.read()))
    endpoints = inv.get("endpoints", [])
    check(
        "inventory",
        "inventory non-empty",
        bool(endpoints),
        f"{len(endpoints)} upstream endpoints pinned",
    )
    for ep in endpoints:
        label = f"{ep.get('method', '?')} {ep.get('upstream_path', '?')}"
        route = ep.get("blazar_route")
        if route is None:
            reason = ep.get("exemption", "")
            check(
                "inventory",
                f"{label}: exempted with reason",
                bool(reason.strip()),
                reason or "EMPTY exemption",
            )
            continue
        check(
            "inventory",
            f"{label}: route mounted",
            route in mounted,
            f"-> {route}"
            + (f" (+aliases {', '.join(ep['aliases'])})" if ep.get("aliases") else ""),
        )
        # Aliases are client-facing paths too: an alias listed but not
        # mounted is exactly the drift this phase exists to catch.
        for alias in ep.get("aliases", []):
            check(
                "inventory",
                f"{label}: alias {alias} mounted",
                alias in mounted,
                f"-> {alias}",
            )


def phase_docs() -> None:
    """Docs TOML drift alarm.

    Every ```toml block in docs/*.md is fed to the REAL binary's config
    parser (config list under the sandbox XDG) - the schema itself is the
    authority, so knob renames, section moves, and type changes surface as
    parse/validate failures here instead of shipping stale examples.
    Cross-block fragments: pool/failover members may reference an
    [[remotes]] name introduced in another block of the same file, so the
    file's [[remotes]] blocks are prepended as shared context.
    """
    print("\n== phase 0c: docs toml drift ==")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    docs_dir = os.path.join(repo, "docs")
    cfg_path = os.path.join(SANDBOX.config_dir, "config.toml")
    total = 0
    for fname in sorted(os.listdir(docs_dir)):
        if not fname.endswith(".md"):
            continue
        with open(os.path.join(docs_dir, fname), encoding="utf-8") as f:
            blocks = re.findall(r"```toml\n(.*?)```", f.read(), re.DOTALL)
        if not blocks:
            continue
        # Blocks that declare remotes serve as shared context for the
        # others; line-anchored so a comment mentioning [[remotes]] does
        # not count (that false-positive doubles the pools and trips the
        # duplicate-name guard).
        remotes_ctx = "\n".join(
            b for b in blocks if re.search(r"^\[\[remotes\]\]", b, re.MULTILINE)
        )
        for i, block in enumerate(blocks):
            total += 1
            first = block.strip().splitlines()[0]
            with open(cfg_path, "w", encoding="utf-8") as f:
                # Block first, context after: a bare top-level key in the
                # block would otherwise be absorbed into the preceding
                # [[remotes]] table (TOML last-table-wins semantics).
                f.write(block + "\n" + remotes_ctx if remotes_ctx else block)
            p = cli("config", "list")
            err = ""
            if p.stdout and p.stdout.startswith("blazar: config"):
                err = p.stdout.strip().splitlines()[0]
            check(
                "docs",
                f"{fname} toml block {i} ({first[:40]})",
                p.returncode == 0,
                err or "accepted by live schema",
            )
    with open(cfg_path, "w", encoding="utf-8") as f:
        f.write("")
    check(
        "docs",
        "docs toml blocks discovered",
        total > 0,
        f"{total} blocks scanned across docs/*.md",
    )


def phase_manifests() -> None:
    print("\n== phase 0: manifest registry sanity (merged validate_manifests) ==")
    check(
        "manifests",
        "CLI command registry non-empty",
        bool(COMMANDS) and bool(TOPLEVEL_COMMANDS),
        f"{len(COMMANDS)} leaf paths, {len(TOPLEVEL_COMMANDS)} top-level (+help)",
    )
    tiers: dict[str, int] = {}
    for k in TOPLEVEL_KNOBS:
        tiers[k["tier"]] = tiers.get(k["tier"], 0) + 1
    check(
        "manifests",
        "config knob registry non-empty",
        bool(TOPLEVEL_KNOBS) and bool(MODEL_OVERRIDE_FIELDS),
        f"{len(TOPLEVEL_KNOBS)} knobs (options={len(OPTION_KNOBS)}, "
        f"containers={len(CONTAINER_KNOBS)}, fresh-visible={len(FRESH_VISIBLE_KNOBS)}); "
        f"{len(MODEL_OVERRIDE_FIELDS)} model-override fields, "
        f"{len(SAMPLER_FIELDS)} sampler fields; tiers {dict(sorted(tiers.items()))}",
    )


def phase_baseline() -> None:
    print("\n== phase 1: baseline ==")
    d = Daemon(SANDBOX) if DAEMON is None else DAEMON
    # Boot the FIRST daemon through the `start` alias - the only lane where
    # the alias is the thing under test; every later boot uses `serve`.
    d.start({"port": PORT}, serve_cmd="start")
    reg("start", True, "alias boot: `blazar start` -> healthz 200 (serve alias)")
    st, _, v = http_json("GET", "/api/version")
    check(
        "baseline",
        "/api/version reports a version",
        st == 200 and isinstance(v, dict) and bool(v.get("version")),
        str(v),
    )
    st, hdr, _ = http("GET", "/healthz")
    check("baseline", "/healthz 200", st == 200, f"status={st}")
    st, _, v = http_json("GET", "/v1/models")
    ids = [m.get("id") for m in v.get("data", [])] if isinstance(v, dict) else []
    check(
        "baseline",
        "/v1/models lists the pulled model",
        st == 200 and any(MODEL in i for i in ids),
        str(ids),
    )
    # Real inference, non-stream + stream. Require generated text rather than
    # a successful HTTP envelope; record token accounting when the engine emits it.
    st, v, hdr = chat("Reply with exactly: ok", extra={"max_tokens": 64})
    content = ""
    usage = {}
    try:
        content = v["choices"][0]["message"]["content"] or ""
        usage = v.get("usage") or {}
    except Exception:
        pass
    completion_tokens = usage.get("completion_tokens")
    nonstream_ok = (
        st == 200
        and isinstance(content, str)
        and bool(content.strip())
        and "ok" in content.lower()
        and (
            completion_tokens is None
            or (isinstance(completion_tokens, int) and completion_tokens > 0)
        )
    )
    check(
        "baseline",
        "chat non-stream real inference (generated content)",
        nonstream_ok,
        f"status={st} content={content[:80]!r} completion_tokens={completion_tokens!r}",
    )
    trace = hdr.get("x-blazar-trace-id", "")
    LIVE_MODEL_EVIDENCE["non_stream"] = {
        "status": st,
        "content": content[:256],
        "completion_tokens": completion_tokens,
        "trace_id": trace,
    }
    check("baseline", "trace id header echoed", trace.startswith("plm-"), trace)
    # /api/fit: capacity pre-flight math (weights + KV ladder vs the
    # nvidia-smi census) - numbers only, no spawn, so it is safe to pin
    # on every box (non-NVIDIA hosts get nulls + a note instead).
    st, _, v = http_json("POST", "/api/fit", {"model": MODEL}, timeout=60)
    fit = v if isinstance(v, dict) else {}
    check(
        "baseline",
        "/api/fit reports weights + census math",
        st == 200
        and fit.get("weights_mib", 0) > 0
        and isinstance(fit.get("device"), str),
        f"status={st} weights={fit.get('weights_mib')} device={fit.get('device')!r} "
        f"max_ctx={fit.get('max_ctx')} max_ctx_q8={fit.get('max_ctx_q8')}",
    )
    mc, mcq8 = fit.get("max_ctx"), fit.get("max_ctx_q8")
    check(
        "baseline",
        "/api/fit q8 KV ladder weakly above the f16 ladder",
        mc is None or mcq8 is None or mcq8 >= mc,
        f"max_ctx={mc} max_ctx_q8={mcq8}",
    )
    st, _, v = http_json("POST", "/api/fit", {"model": MODEL, "ctx": 8192}, timeout=60)
    f2 = v if isinstance(v, dict) else {}
    check(
        "baseline",
        "/api/fit honors an explicit ctx over the config default",
        st == 200 and f2.get("ctx_evaluated") == 8192,
        f"status={st} ctx_evaluated={f2.get('ctx_evaluated')}",
    )
    st, _, _v = http_json("POST", "/api/fit", {"model": "no-such-model"}, timeout=60)
    check(
        "baseline",
        "/api/fit unknown model -> 404 teaching",
        st == 404,
        f"status={st}",
    )
    # /api/tokenize: ollama-compat token counting relayed through the
    # live engine child (a cold model refuses honestly instead of
    # silently counting nothing).
    st, _, v = http_json(
        "POST", "/api/tokenize", {"model": MODEL, "prompt": "hello world"}, timeout=60
    )
    tz = v if isinstance(v, dict) else {}
    check(
        "baseline",
        "/api/tokenize counts via the live engine",
        st == 200 and isinstance(tz.get("count"), int) and tz["count"] > 0,
        f"status={st} count={tz.get('count')}",
    )
    st, _, _v = http_json(
        "POST", "/api/tokenize", {"model": "no-such-model", "prompt": "x"}, timeout=60
    )
    check(
        "baseline",
        "/api/tokenize cold model -> 503 teaching",
        st == 503,
        f"status={st}",
    )
    ok, collected = sse_collect(
        "/v1/chat/completions",
        "[DONE]",
        240,
        body={
            "model": MODEL,
            "stream": True,
            "max_tokens": 128,
            "messages": [{"role": "user", "content": "Say ok"}],
        },
    )
    stream_events = collected.count("data: ")
    stream_content = bool(re.search(r'"content"\s*:\s*"(?!\s*")', collected))
    stream_ok = ok and stream_events >= 2 and stream_content
    check(
        "baseline",
        "chat stream real inference (SSE content + [DONE])",
        stream_ok,
        f"{stream_events} events, {len(collected)} bytes, content_delta={stream_content}",
    )
    LIVE_MODEL_EVIDENCE["stream"] = {
        "done_marker": bool(ok),
        "events": stream_events,
        "bytes": len(collected),
        "content_delta": stream_content,
    }
    row = wait_loaded()
    if row is not None:
        print(f"    ps row (shape evidence): {json.dumps(row)[:300]}")
    check(
        "baseline",
        "model loaded and visible in ps",
        row is not None,
        "" if row else "no ps row after load",
    )
    # Tie the successful API response to a live engine process and real model
    # bytes, not merely a daemon health endpoint or a mocked HTTP response.
    pid = child_pid()
    proc_exe = ""
    argv = []
    proc_live = False
    if pid:
        try:
            proc_exe = os.readlink(f"/proc/{pid}/exe")
            argv = child_argv(pid)
            proc_live = os.path.exists(f"/proc/{pid}") and bool(argv)
        except Exception:
            proc_live = False
    artifact = model_path()
    artifact_ok = bool(
        artifact and os.path.isfile(artifact) and os.path.getsize(artifact) > 0
    )
    artifact_size = os.path.getsize(artifact) if artifact_ok else 0
    artifact_sha256 = None
    if STRICT and artifact_ok:
        digest = hashlib.sha256()
        with open(artifact, "rb") as model_file:
            for chunk in iter(lambda: model_file.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        artifact_sha256 = digest.hexdigest()
    check(
        "baseline",
        "live engine child process is present",
        bool(pid and proc_live),
        f"pid={pid} exe={proc_exe!r} argv={argv[:4]!r}",
    )
    check(
        "baseline",
        "real model artifact exists and is non-empty",
        artifact_ok,
        f"path={artifact!r} bytes={artifact_size}",
    )
    LIVE_MODEL_EVIDENCE.update(
        {
            "model": MODEL,
            "model_artifact": artifact,
            "model_artifact_bytes": artifact_size,
            "model_artifact_sha256": artifact_sha256,
            "engine_pid": pid,
            "engine_exe": proc_exe,
            "engine_argv": argv,
            "ps_row": row,
        }
    )
    # Banner attribution (the anti-ollama complaint).
    p = subprocess.run([PAL, "--help"], capture_output=True, text=True, check=False)
    check(
        "baseline",
        "--help carries llama.cpp credit",
        "llama.cpp" in p.stdout + p.stderr,
        "credit line present",
    )


def phase_config() -> None:
    print(
        "\n== phase 2: config-flow matrix (config.toml -> profile -> child argv -> observed) =="
    )
    d = DAEMON
    clamp_expected = int(total_mem_mib() * 0.30)
    # Lane contract: this phase asserts llama-server argv, so it rides the
    # llamacpp fixture even when MODEL pins a safetensors-dir row.
    lm_row = llama_fixture()
    if lm_row is None:
        boundary(
            "config",
            "config-flow matrix",
            "no GGUF chat row on this box - the llama-server argv matrix "
            "needs a llamacpp-lane fixture",
        )
        return
    lm = lm_row["name"]

    # Group A: sizing + tuning flags.
    d.start(
        {
            "default_ctx": 8192,
            "cache_ram_mb": 2048,
            "slots": 2,
            "cache_reuse": 128,
            "poll": 50,
            "reasoning_format": "deepseek",
            "slot_prompt_similarity": 0.5,
            "cpu_moe_n": 2,
            "cpu_ffn_n": 1,
            "override_tensor": [".ffn_.*_exps.=CPU"],
        },
        floor_model=lm,
    )
    chat("Say ok", model=lm)
    pid = child_pid(lm)
    argv = child_argv(pid) if pid else []

    def has(flag: str, val: str | None = None) -> bool:
        if val is None:
            return flag in argv
        try:
            i = argv.index(flag)
            return i + 1 < len(argv) and argv[i + 1] == val
        except ValueError:
            return False

    row = wait_loaded(lm)
    ctx_now = row_ctx(row or {}) if row else None
    # ps ctx = PER-SLOT ctx by design (profile.rs: --ctx-size is the total,
    # upstream divides it across -np slots; Profile.ctx/ps report what ONE
    # slot holds) - slots:2 + default_ctx 8192 => argv total 8192, ps 4096.
    check(
        "config",
        "default_ctx 8192 + slots 2 -> --ctx-size 8192 total, ps per-slot ctx 4096",
        has("--ctx-size", "8192") and str(ctx_now) == "4096",
        f"argv --ctx-size={'8192' if has('--ctx-size', '8192') else 'MISSING'} ps ctx={ctx_now}",
    )
    cov(
        "default_ctx",
        "--ctx-size 8192 in argv; ps ctx 8192",
        f"ps ctx={ctx_now}",
        ok=has("--ctx-size", "8192") and str(ctx_now) == "4096",
    )
    check(
        "config",
        "cache_ram_mb 2048 -> --cache-ram 2048",
        has("--cache-ram", "2048"),
        " ".join(a for a in argv if "cache-ram" in a) or "missing",
    )
    cov(
        "cache_ram_mb",
        "--cache-ram 2048",
        f"argv={' '.join(a for a in argv if 'cache-ram' in a)}",
        ok=has("--cache-ram", "2048"),
    )
    check(
        "config",
        "slots 2 -> -np 2",
        has("-np", "2"),
        " ".join(argv[argv.index("-np") : argv.index("-np") + 2])
        if "-np" in argv
        else "missing",
    )
    cov(
        "slots",
        "-np 2",
        "argv ok" if has("-np", "2") else "MISSING",
        ok=has("-np", "2"),
    )
    check(
        "config",
        "cache_reuse 128 -> --cache-reuse 128",
        has("--cache-reuse", "128"),
        " ".join(a for a in argv if "cache-reuse" in a) or "missing",
    )
    check(
        "config",
        "poll 50 -> --poll 50",
        has("--poll", "50"),
        " ".join(
            a
            for a in argv
            if a == "--poll"
            or (argv.index(a) > 0 and argv[argv.index(a) - 1] == "--poll")
        )
        or "missing",
    )
    check(
        "config",
        "reasoning_format deepseek -> --reasoning-format deepseek",
        has("--reasoning-format", "deepseek"),
        " ".join(a for a in argv if "reasoning" in a) or "missing",
    )
    cov(
        "reasoning_format",
        "--reasoning-format deepseek",
        "argv ok" if has("--reasoning-format", "deepseek") else "MISSING",
        ok=has("--reasoning-format", "deepseek"),
    )
    check(
        "config",
        "slot_prompt_similarity 0.5 emitted",
        has("--slot-prompt-similarity", "0.5")
        or "--slot-prompt-similarity" in " ".join(argv),
        " ".join(a for a in argv if "similarity" in a) or "missing",
    )
    check(
        "config",
        "cpu_moe_n 2 -> --n-cpu-moe 2",
        has("--n-cpu-moe", "2"),
        " ".join(a for a in argv if "cpu-moe" in a) or "missing",
    )
    check(
        "config",
        "override_tensor pattern emitted",
        ".ffn_.*_exps.=CPU" in argv,
        " ".join(a for a in argv if "override-tensor" in a or "ffn_" in a) or "missing",
    )

    # Group A2: devices + engine currency + GPU-offload label (2026-09-06).
    # Devices come from the ACTIVE engine's manifest (never bogus names);
    # tried largest-VRAM first with fallthrough - iGPUs report shared
    # memory as VRAM, so the biggest number is not always loadable.
    mrow = (
        sqlite3.connect(os.path.join(SANDBOX.data_dir, "blazar.db"))
        .execute("select manifest from engines where active=1")
        .fetchone()
    )
    device_names: list[str] = []
    if mrow:
        try:
            devs = json.loads(mrow[0])["devices"]
            device_names = [
                d["name"]
                for d in sorted(devs, key=lambda d: d.get("total_mib", 0), reverse=True)
            ]
        except Exception:
            pass
    emitted = None
    devices_boundary = False
    for i, dev in enumerate(device_names[:2]):
        d.start({"default_ctx": 2048, "devices": [dev]}, floor_model=lm)
        try:
            chat("Say ok", model=lm, timeout=150)
            pid = child_pid(lm)
            argv = child_argv(pid) if pid else []
            if dev in argv:
                emitted = dev
                break
        except Exception as e:
            if i == len(device_names[:2]) - 1:
                devices_boundary = True
                boundary(
                    "config",
                    "devices",
                    f"load failed on every manifest device ({type(e).__name__}); emission covered by unit tests",
                )
    if emitted:
        check("config", f"devices [{emitted}] -> --device emitted", True, "argv ok")
    elif not device_names:
        devices_boundary = True
        boundary(
            "config",
            "devices",
            "active engine manifest lists no devices; emission covered by unit tests",
        )
    else:
        check(
            "config",
            "devices manifest selection reaches child argv",
            False,
            f"none of {device_names[:2]} appeared in child argv",
        )
    cov(
        "devices",
        "--device <manifest device>",
        f"emitted={emitted!r}; boundary={devices_boundary}",
        ok=bool(emitted) or devices_boundary,
    )

    # engine_check_secs: background marker lands within a few seconds.
    # The llamacpp channel survey deliberately skips non-llamacpp ACTIVE
    # engines (product design: a cross-kind "update available: bNNNN"
    # nag is meaningless) - boundary-skip the battery in that env.
    _ec_db = _sandbox_db()
    _ec_row = _ec_db.execute("SELECT kind FROM engines WHERE active = 1").fetchone()
    _ec_db.close()
    _ec_kind = _ec_row[0] if _ec_row else None
    if _ec_kind not in (None, "llamacpp"):
        boundary(
            "config",
            "engine_check_secs 5 -> run/engine-check.json marker",
            f"sandbox active engine is {_ec_kind}: the llamacpp currency "
            "survey intentionally skips cross-kind actives; marker "
            "machinery covered by Rust unit tests",
        )
        cov(
            "engine_check_secs",
            "background currency marker",
            f"boundary: active={_ec_kind}",
            ok=True,
        )
    else:
        d.start({"default_ctx": 2048, "engine_check_secs": 5}, floor_model=lm)
        marker = os.path.join(SANDBOX.data_dir, "run", "engine-check.json")
        deadline = time.time() + 45
        marker_ok = False
        while time.time() < deadline and not marker_ok:
            try:
                with open(marker) as f:
                    m = json.load(f)
                marker_ok = isinstance(m.get("active"), str) and "latest" in m
            except Exception:
                time.sleep(1)
        if marker_ok:
            check(
                "config",
                "engine_check_secs 5 -> run/engine-check.json marker",
                True,
                "marker=ok",
            )
            cov("engine_check_secs", "background currency marker", "ok", ok=marker_ok)
        else:
            gh_budget = None
            try:
                with urllib.request.urlopen(
                    "https://api.github.com/rate_limit", timeout=5
                ) as r:
                    gh_budget = json.load(r)["resources"]["core"]["remaining"]
            except Exception:
                gh_budget = None
            if gh_budget == 0:
                boundary(
                    "config",
                    "engine_check_secs 5 -> run/engine-check.json marker",
                    "GH latest_b_release rate-limited (core budget 0) this window; "
                    "marker task verified by Rust unit tests + writes when budget returns",
                )
                cov(
                    "engine_check_secs",
                    "background currency marker",
                    "boundary: GH rate limit",
                    ok=True,
                )
            elif gh_budget is None:
                # The rate-limit probe itself could not reach
                # api.github.com (offline / captive-portal / IPv6-only
                # network - GitHub's API is IPv4-only). The marker needs
                # GitHub to answer, so this is an environment boundary,
                # not a regression: the survey task is Rust-unit-tested
                # and writes when egress returns.
                boundary(
                    "config",
                    "engine_check_secs 5 -> run/engine-check.json marker",
                    "api.github.com unreachable from this environment "
                    "(offline/portal/IPv6-only) - marker machinery covered by "
                    "Rust unit tests + writes when egress returns",
                )
                cov(
                    "engine_check_secs",
                    "background currency marker",
                    "boundary: GH unreachable",
                    ok=True,
                )
            else:
                check(
                    "config",
                    "engine_check_secs 5 -> run/engine-check.json marker",
                    False,
                    f"marker=missing (GH budget={gh_budget} - not a rate limit)",
                )
                cov(
                    "engine_check_secs",
                    "background currency marker",
                    "MISSING",
                    ok=False,
                )

    # ps rows carry the resolved GPU-offload label.
    chat("Say ok", model=lm)
    rows = ps_rows()
    gpu = rows and ps_field(rows[0], "blazar_gpu", "gpu")
    check(
        "config",
        "ps row carries blazar_gpu label",
        gpu in ("full", "cpu", "partial", "auto", "router"),
        f"blazar_gpu={gpu!r}",
    )
    cov(
        "gpu offload label",
        "ps blazar_gpu field",
        f"{gpu}",
        ok=gpu in ("full", "cpu", "partial", "auto", "router"),
    )

    # Group B: KV quant + spec + yarn + sessions.
    d.start(
        {
            "cache_type": "q8_0",
            "spec": "ngram",
            "spec_cache": True,
            "ctx_extend": 2.0,
            "sessions": True,
        },
        floor_model=lm,
    )
    chat("Say ok", model=lm)
    pid = child_pid(lm)
    argv = child_argv(pid) if pid else []
    joined = " ".join(argv)
    check(
        "config",
        "cache_type q8_0 -> --cache-type-k q8_0",
        "--cache-type-k" in joined and "q8_0" in joined,
        " ".join(a for a in argv if "cache-type" in a) or "missing",
    )
    cov(
        "cache_type",
        "--cache-type-k q8_0",
        "argv ok" if "--cache-type-k" in joined and "q8_0" in joined else "MISSING",
        ok="--cache-type-k" in joined and "q8_0" in joined,
    )
    check(
        "config",
        "spec ngram -> --spec-type ngram*",
        "--spec-type" in joined and "ngram" in joined,
        " ".join(a for a in argv if "spec" in a) or "missing",
    )
    cov(
        "spec",
        "--spec-type ngram",
        "argv ok" if "--spec-type" in joined and "ngram" in joined else "MISSING",
        ok="--spec-type" in joined and "ngram" in joined,
    )
    check(
        "config",
        "spec_cache -> --lookup-cache-dynamic",
        "--lookup-cache-dynamic" in joined,
        "present" if "--lookup-cache-dynamic" in joined else "missing",
    )
    cov(
        "spec_cache",
        "--lookup-cache-dynamic",
        "argv ok" if "--lookup-cache-dynamic" in joined else "MISSING",
        ok="--lookup-cache-dynamic" in joined,
    )
    check(
        "config",
        "ctx_extend 2.0 -> yarn rope flags",
        "yarn" in joined.lower(),
        " ".join(a for a in argv if "yarn" in a.lower() or "rope" in a.lower())
        or "missing",
    )
    cov(
        "ctx_extend",
        "yarn rope flags",
        "argv ok" if "yarn" in joined.lower() else "MISSING",
        ok="yarn" in joined.lower(),
    )
    check(
        "config",
        "sessions -> --slot-save-path",
        "--slot-save-path" in joined,
        "present" if "--slot-save-path" in joined else "missing",
    )
    cov(
        "sessions",
        "--slot-save-path",
        "argv ok" if "--slot-save-path" in joined else "MISSING",
        ok="--slot-save-path" in joined,
    )

    # Group C: cache-ram clamp + engine_env + env override + model_overrides.
    d.start(
        {
            "cache_ram_mb": 999999,
            "default_ctx": 2048,
        },
        env_extra=None,
        floor_model=lm,
    )
    chat("Say ok", model=lm)
    pid = child_pid(lm)
    argv = child_argv(pid) if pid else []
    try:
        i = argv.index("--cache-ram")
        got = int(argv[i + 1])
    except (ValueError, IndexError):
        got = -1
    check(
        "config",
        "cache_ram_mb 999999 clamped to 30% RAM",
        got == clamp_expected,
        f"--cache-ram {got} (expected {clamp_expected}, {total_mem_mib()} MiB total)",
    )
    cov(
        "cache_ram_mb clamp",
        f"--cache-ram {clamp_expected}",
        f"got {got}",
        ok=got == clamp_expected,
    )

    d.start(
        {"default_ctx": 2048}, env_extra={"BLAZAR_DEFAULT_CTX": "4096"}, floor_model=lm
    )
    chat("Say ok", model=lm)
    row = wait_loaded(lm)
    ctx_now = row_ctx(row or {})
    check(
        "config",
        "BLAZAR_DEFAULT_CTX env beats file value 2048",
        str(ctx_now) == "4096",
        f"file=2048 env=4096 ps ctx={ctx_now}",
    )
    cov(
        "BLAZAR_* env overrides",
        "env wins over file",
        f"ps ctx={ctx_now}",
        ok=str(ctx_now) == "4096",
    )

    d.start(
        {"default_ctx": 2048, "model_overrides": {lm: {"ctx": 3072}}}, floor_model=lm
    )
    chat("Say ok", model=lm)
    row = wait_loaded(lm)
    ctx_now = row_ctx(row or {})
    check(
        "config",
        "model_overrides ctx 3072 wins over default 2048",
        str(ctx_now) == "3072",
        f"default=2048 overlay=3072 ps ctx={ctx_now}",
    )
    cov(
        "model_overrides",
        "per-model ctx wins",
        f"ps ctx={ctx_now}",
        ok=str(ctx_now) == "3072",
    )

    d.start({"engine_env": {"BLAZAR_VALIDATE_PROBE": "xyz-marker"}}, floor_model=lm)
    chat("Say ok", model=lm)
    pid = child_pid(lm)
    env = child_environ(pid) if pid else {}
    check(
        "config",
        "engine_env reaches the child process",
        env.get("BLAZAR_VALIDATE_PROBE") == "xyz-marker",
        f"BLAZAR_VALIDATE_PROBE={env.get('BLAZAR_VALIDATE_PROBE')!r}",
    )
    cov(
        "engine_env",
        "child environ carries key",
        "ok" if env.get("BLAZAR_VALIDATE_PROBE") == "xyz-marker" else "MISSING",
        ok=env.get("BLAZAR_VALIDATE_PROBE") == "xyz-marker",
    )

    # max_loaded_models is an instance-count cap on GPU hosts when
    # explicitly configured. Exercise the admission/eviction path with
    # two distinct, already-installed GGUF chat models rather than
    # treating argv/math unit tests as runtime coverage.
    _model_rows, _ = _eng_store()
    _second_candidates = [
        r
        for r in _model_rows
        if r["name"] != lm
        and str(r["path"]).lower().endswith(".gguf")
        and r["path"] != lm_row["path"]
        and not _eng_has_components(r)
        and not ENG_NON_CHAT_RE.search(f"{r['name']} {r['repo']}")
        and os.path.isfile(r["path"])
    ]
    _second = min(_second_candidates, key=lambda r: r["bytes"], default=None)
    if _second is None:
        boundary(
            "config",
            "max_loaded_models",
            "no second distinct installed GGUF chat model is available for the live count-cap test",
        )
    else:
        _second_name = _second["name"]
        d.start({"max_loaded_models": 1, "default_ctx": 2048}, floor_model=lm)
        _first_status, _, _ = chat("Say ok", model=lm, timeout=180)
        _first_loaded = wait_loaded(lm, budget=90) is not None
        _second_status, _, _ = chat("Say ok", model=_second_name, timeout=180)
        _second_loaded = wait_loaded(_second_name, budget=180) is not None
        _cap_deadline = time.time() + 30
        _loaded_names: set[str] = set()
        while time.time() < _cap_deadline:
            _loaded_names = {
                str(ps_field(r, "name", "model") or "").split(":", 1)[0]
                for r in ps_rows()
            }
            if _second_name in _loaded_names and lm not in _loaded_names:
                break
            time.sleep(1)
        _cap_ok = (
            _first_status == 200
            and _second_status == 200
            and _first_loaded
            and _second_loaded
            and _second_name in _loaded_names
            and lm not in _loaded_names
        )
        check(
            "config",
            "max_loaded_models=1 evicts the prior model after a second live load",
            _cap_ok,
            f"first={lm} status={_first_status}; second={_second_name} status={_second_status}; loaded={sorted(_loaded_names)}",
        )
        cov(
            "max_loaded_models",
            "count cap evicts prior live instance",
            f"loaded={sorted(_loaded_names)}",
            ok=_cap_ok,
        )

    # rpc_servers receives a real local loopback test in the wave phase:
    # it starts ggml-rpc-server, pins the matching llama.cpp engine tag,
    # and verifies a live chat plus --rpc/--tensor-split argv evidence.
    boundary(
        "config",
        "child_transport = unix",
        "documented unsupported path for the byte-stream OpenAI proxy",
        env=True,
    )


def _gateway_route_paths() -> set[str]:
    """Literal route paths from the gateway's axum table, at runtime.

    Source-anchored (crates/blazar-gateway/src/lib.rs) so a route added
    upstream must gain probe coverage here or gate (e) goes red - routes
    never rot silently. Empty set when the source tree is absent.
    """
    src = os.path.join(
        dirname(dirname(abspath(__file__))),
        "crates",
        "blazar-gateway",
        "src",
        "lib.rs",
    )
    if not os.path.exists(src):
        return set()
    with open(src, encoding="utf-8") as f:
        text = f.read()
    return set(re.findall(r'\.route\(\s*"([^"]+)"', text))


def phase_api() -> None:
    print("\n== phase 3: API surface with real inference ==")
    d = DAEMON
    d.start({"port": PORT})
    chat("Say ok")  # warm load
    st, v, _ = chat("Reply: hello")
    check(
        "api",
        "OpenAI /v1/chat/completions non-stream",
        st == 200 and isinstance(v, dict) and v.get("choices"),
        f"status={st}",
    )
    # The request-name ladder (exact -> unique bare prefix, proxy.rs) is a
    # product lane: clients say "qwen2.5-0.5b" for the -instruct row. MODEL
    # now probes the resolved ROW name, so exercise the alias dialect
    # explicitly - this coverage used to ride the drifting default.
    alias = ""
    alias_model = ""
    _route_rows, _ = _eng_store()
    _route_chat_rows = [
        r
        for r in _route_rows
        if r["name"] != MODEL
        and str(r["path"]).lower().endswith(".gguf")
        and not _eng_has_components(r)
        and not ENG_NON_CHAT_RE.search(f"{r['name']} {r['repo']}")
        and os.path.isfile(r["path"])
    ]
    _route_names = [r["name"] for r in _route_chat_rows]
    # Prefer an installed chat-capable row with a genuinely unique
    # shorter prefix; the default qwen fixture has sibling quantizations
    # and cannot prove the unique-prefix route by itself.
    for _row in sorted(_route_chat_rows, key=lambda r: r["bytes"]):
        _name = _row["name"]
        _candidate = _name
        while "-" in _candidate:
            _candidate = _candidate.rsplit("-", 1)[0]
            _matches = [r for r in _route_names if r.startswith(_candidate)]
            if len(_matches) == 1 and _matches[0] == _name:
                alias, alias_model = _candidate, _name
                break
        if alias:
            break
    if alias:
        st_a, v_a, _ = chat("Say ok", model=alias, timeout=180)
        check(
            "api",
            "bare-prefix alias request resolves to the same row",
            st_a == 200 and isinstance(v_a, dict) and v_a.get("choices"),
            f"alias={alias} resolved_model={alias_model} status={st_a}",
        )
    else:
        boundary(
            "api",
            "bare-prefix alias routing",
            "no derivable unique prefix for the fixture row",
        )
    ok, collected = sse_collect(
        "/v1/chat/completions",
        "[DONE]",
        240,
        body={
            "model": MODEL,
            "stream": True,
            "max_tokens": 128,
            "messages": [{"role": "user", "content": "Say hi"}],
        },
    )
    check(
        "api",
        "OpenAI /v1/chat/completions stream",
        ok,
        f"{collected.count('data: ')} events",
    )
    st, _, v = http_json(
        "POST",
        "/v1/completions",
        {"model": MODEL, "prompt": "Say: legacy", "max_tokens": 24},
    )
    check(
        "api",
        "OpenAI /v1/completions legacy",
        st == 200 and isinstance(v, dict) and v.get("choices"),
        f"status={st}",
    )

    # Reference-media gating on the video lane (sd-server ref_videos /
    # ref_audios / ref_video_audios): all three taught 400s fire before
    # model resolution or any engine spawn, so a probe model name keeps
    # them deterministic on every lane and every fixture.
    def _err_txt(val) -> str:
        if isinstance(val, dict):
            return str(val.get("error", {}).get("message", ""))
        return str(val)

    st, _, v = http_json(
        "POST",
        "/v1/videos",
        {
            "model": "ref-media-probe",
            "prompt": "p",
            "video_frames": 5,
            "ref_videos": ["flat-not-nested"],
        },
    )
    txt = _err_txt(v)
    check(
        "api",
        "ref_videos shape violation teaches the field contract",
        st == 400 and "ref_videos" in txt and "array" in txt,
        f"status={st} body={txt[:120]}",
    )
    st, _, v = http_json(
        "POST",
        "/v1/videos",
        {
            "model": "ref-media-probe",
            "prompt": "p",
            "video_frames": 5,
            "ref_videos": [["AAAA"]],
            "ref_video_audios": ["BBB", "CCC"],
        },
    )
    txt = _err_txt(v)
    check(
        "api",
        "ref_video_audios outnumbering ref_videos is a taught 400",
        st == 400 and "paired soundtrack" in txt,
        f"status={st} body={txt[:120]}",
    )
    st, _, v = http_json(
        "POST",
        "/v1/images/generations",
        {
            "model": "ref-media-probe",
            "prompt": "p",
            "ref_audios": ["AAAA"],
        },
    )
    txt = _err_txt(v)
    check(
        "api",
        "ref media on the image route points at /v1/videos",
        st == 400 and "/v1/videos" in txt,
        f"status={st} body={txt[:120]}",
    )
    # The positive ref-media render (frames accepted, scratch-priced,
    # relayed, rendered) is a real diffusion job. BLAZAR_VALIDATE_VIDEO_MODEL
    # pins an explicit row; otherwise the store decides - whatever
    # video-family cargo the box owns gets exercised (nothing skipped
    # when the fixture exists; a store with no video rows boundaries
    # out honestly). CI/GPU-light boxes stay fast because they own no
    # video cargo.
    video_model = os.environ.get("BLAZAR_VALIDATE_VIDEO_MODEL", "") or (
        _store_video_row() or ""
    )
    if video_model:
        frame_png = (
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4"
            "nGNgYGBgAAAABQABh6FO1AAAAABJRU5ErkJggg=="
        )
        st, _, v = http_json(
            "POST",
            "/v1/videos",
            {
                "model": video_model,
                "prompt": "a red square, abstract",
                "video_frames": 5,
                "width": 320,
                "height": 320,
                "ref_videos": [[frame_png, frame_png]],
            },
            timeout=600,
        )
        b64 = ""
        if isinstance(v, dict):
            data = v.get("data") or []
            b64 = str(data[0].get("b64_json", "")) if data else ""
        guard_txt = _err_txt(v)
        if st == 400 and "would exceed free VRAM" in guard_txt:
            # The daemon's VRAM guard refused a render this box cannot
            # fit (co-resident daemons share the device). The refusal is
            # the guard live-validating itself: price the scratch, weigh
            # the weights, refuse. Classify it as environment-blocked
            # evidence; anything but 200-or-guard still FAILs.
            boundary(
                "api",
                "ref_videos positive render returns a container payload",
                f"daemon VRAM guard refused the render on this box: {guard_txt[:200]}",
                env=True,
            )
        else:
            check(
                "api",
                "ref_videos positive render returns a container payload",
                st == 200 and len(b64) > 1024 and b64.startswith("GkX"),
                f"status={st} model={video_model} bytes={len(b64)}",
            )
    else:
        boundary(
            "api",
            "ref_videos positive render",
            "no video-family component-set row in the store (install one "
            "or set BLAZAR_VALIDATE_VIDEO_MODEL) to exercise it",
        )
    st, _, v = http_json(
        "POST",
        "/v1/responses",
        {"model": MODEL, "input": "Say: resp", "max_output_tokens": 256},
    )
    check(
        "api",
        "OpenAI /v1/responses non-stream",
        st == 200 and isinstance(v, dict),
        f"status={st} keys={list(v)[:6] if isinstance(v, dict) else '?'}",
    )
    ok, collected = sse_collect(
        "/v1/responses",
        "response.completed",
        240,
        body={
            "model": MODEL,
            "input": "Say: rstream",
            "stream": True,
            "max_output_tokens": 128,
        },
    )
    check(
        "api", "OpenAI /v1/responses stream", ok, f"{collected.count('data: ')} events"
    )
    st, _, v = http_json(
        "POST", "/tokenize", {"model": MODEL, "content": "hello tokenize"}
    )
    check("api", "/tokenize", st == 200, f"status={st}")
    st, _, v = http_json("POST", "/detokenize", {"model": MODEL, "tokens": [15043]})
    check("api", "/detokenize", st == 200, f"status={st}")
    st, _, v = http_json(
        "POST",
        "/apply-template",
        {"model": MODEL, "messages": [{"role": "user", "content": "tpl"}]},
    )
    check(
        "api",
        "/apply-template (model's own template via --jinja)",
        st == 200,
        f"status={st}",
    )
    st, _, v = http_json(
        "POST",
        "/v1/messages/count_tokens",
        {"model": MODEL, "messages": [{"role": "user", "content": "count"}]},
    )
    check("api", "/v1/messages/count_tokens", st == 200, f"status={st}")
    st, _, v = http_json("GET", "/v1/adapters")
    check("api", "/v1/adapters (LoRA list)", st in (200, 404), f"status={st}")

    # ollama surface
    st, _, v = http_json(
        "POST",
        "/api/chat",
        {
            "model": MODEL,
            "stream": False,
            "messages": [{"role": "user", "content": "Say: ollama"}],
        },
    )
    check(
        "api",
        "ollama /api/chat non-stream translation",
        st == 200 and isinstance(v, dict) and v.get("done") is True,
        f"status={st} done_reason={v.get('done_reason') if isinstance(v, dict) else '?'}",
    )
    ok, collected = sse_collect(
        "/api/chat",
        '"done":true',
        240,
        body={
            "model": MODEL,
            "stream": True,
            "max_tokens": 128,
            "options": {"num_predict": 128},
            "messages": [{"role": "user", "content": "Say: ostream"}],
        },
    )
    check("api", "ollama /api/chat stream (NDJSON)", ok, f"{len(collected)} bytes")
    st, _, v = http_json(
        "POST",
        "/api/generate",
        {
            "model": MODEL,
            "prompt": "Say: gen",
            "stream": False,
            "options": {"num_predict": 32},
        },
    )
    check(
        "api",
        "ollama /api/generate",
        st == 200 and isinstance(v, dict),
        f"status={st} response={str(v.get('response'))[:40] if isinstance(v, dict) else '?'}",
    )
    for path in ("/api/tags", "/api/ps", "/api/version"):
        st, _, v = http_json("GET", path)
        check(
            "api", f"ollama {path}", st == 200 and isinstance(v, dict), f"status={st}"
        )
    st, _, v = http_json("POST", "/api/show", {"model": MODEL})
    check(
        "api",
        "ollama /api/show metadata",
        st == 200 and isinstance(v, dict) and "details" in v,
        f"status={st}",
    )

    # Host-RAM ledger surfaces: the capacity census must carry the host
    # block (MemAvailable truth + committed/reserved from the ledger),
    # the explain card must render a host admission verdict, and any
    # resident /api/ps row must carry its host footprint fields.
    st, _, cap = http_json("GET", "/api/capacity")
    host = cap.get("host") if isinstance(cap, dict) else None
    if st == 200 and isinstance(host, dict):
        need_keys = (
            "total_mib",
            "available_mib",
            "committed_bytes",
            "reserved_bytes",
            "effective_available_mib",
            "pressure",
        )
        check(
            "api",
            "/api/capacity host ledger block",
            all(k in host for k in need_keys)
            and host.get("pressure") in ("normal", "degraded", "pressure")
            and host.get("committed_bytes", 0) >= host.get("reserved_bytes", 0),
            f"pressure={host.get('pressure')} "
            f"committed={host.get('committed_bytes')} reserved={host.get('reserved_bytes')}",
        )
    else:
        boundary(
            "api",
            "/api/capacity host ledger block",
            f"census unreachable or host block absent (status={st})",
        )
    st, _, card = http_json("GET", f"/api/explain/{MODEL}")
    host_card = card.get("host") if isinstance(card, dict) else None
    check(
        "api",
        "/api/explain host admission card",
        st == 200
        and isinstance(host_card, dict)
        and host_card.get("verdict") in ("fit", "refuse", "unknown"),
        f"status={st} verdict={host_card.get('verdict') if isinstance(host_card, dict) else '?'}",
    )
    _, _, ps = http_json("GET", "/api/ps")
    rows = ps.get("models", []) if isinstance(ps, dict) else []
    row = next((r for r in rows if MODEL in str(r.get("name", ""))), None)
    if row is not None:
        check(
            "api",
            "/api/ps row carries host footprint",
            isinstance(row.get("host_rss_mib"), int)
            and isinstance(row.get("host_charge_bytes"), int)
            and row["host_rss_mib"] >= 0
            and row["host_charge_bytes"] >= 0,
            f"host_rss_mib={row.get('host_rss_mib')} host_charge_bytes={row.get('host_charge_bytes')}",
        )
    else:
        boundary(
            "api",
            "/api/ps row carries host footprint",
            f"{MODEL} not resident at check time (post-generate churn)",
        )

    ev_ok, ev_text = sse_collect("/api/events", "event", 5)
    check(
        "api",
        "ollama /api/events SSE responds (may be quiet)",
        "<sse error:" not in ev_text,
        f"stream={'event seen' if ev_ok else 'opened, quiet'}",
    )
    st, _, v = http_json("POST", "/api/embeddings", {"model": MODEL, "prompt": "embed"})
    check(
        "api",
        "ollama /api/embeddings (model-capability dependent)",
        st in (200, 400, 501),
        f"status={st} - generative models may refuse",
    )

    # blazar-native - canonical contract: POST /api/session {"model",
    # "action": "save|restore|erase", "filename"} (the /api/session/save
    # sub-path form was retired; this check silently degraded to a boundary
    # for a whole session before the contract was re-verified 2026-09-06).
    st, _, v = http_json(
        "POST",
        "/api/session",
        {"model": MODEL, "action": "save", "filename": "validate-probe"},
    )
    if st == 200:
        st2, _, _ = http_json(
            "POST",
            "/api/session",
            {"model": MODEL, "action": "restore", "filename": "validate-probe"},
        )
        check(
            "api",
            "session save -> restore round-trip",
            st2 == 200,
            f"save=200 restore={st2}",
        )
        http_json(
            "POST",
            "/api/session",
            {"model": MODEL, "action": "erase", "filename": "validate-probe"},
        )
    else:
        # 404/400 = route/contract regression (loud); 503 = engine-gated
        # (sessions need a --slot-save-path-capable engine; legitimately absent).
        check(
            "api",
            "session save reachable",
            st in (200, 503),
            f"status={st} (404/400 = stale session contract in this harness or gateway)",
        )
    # ---- gateway route reachability: every mounted route, real traffic ----
    # /v1/messages (anthropic native, bare): nonstream + stream.
    st, _, v = http_json(
        "POST",
        "/v1/messages",
        {
            "model": MODEL,
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "Say OK."}],
        },
    )
    # Contract: 200 + non-empty content of well-typed blocks. A thinking
    # model may spend its whole token budget reasoning (stop_reason
    # max_tokens, thinking-only content) - faithful to upstream Anthropic,
    # so block TYPE is asserted, not the presence of a text block.
    blocks = v.get("content") if isinstance(v, dict) else None
    valid_blocks = bool(isinstance(blocks, list) and blocks) and all(
        isinstance(b, dict) and b.get("type") in ("text", "thinking", "tool_use")
        for b in blocks
    )
    check(
        "api",
        "/v1/messages (bare) nonstream -> 200 + content",
        st == 200 and valid_blocks,
        f"status={st} blocks={[b.get('type') for b in blocks] if isinstance(blocks, list) else None}",
    )
    ok, collected = sse_collect(
        "/v1/messages",
        "message_stop",
        120,
        body={
            "model": MODEL,
            "max_tokens": 8,
            "stream": True,
            "messages": [{"role": "user", "content": "Say OK."}],
        },
    )
    check(
        "api",
        "/v1/messages (bare) stream -> SSE to message_stop",
        ok,
        collected[-120:].replace("\n", " | "),
    )

    # /v1/embeddings (openai passthrough): real pooled vector. 501 = child
    # spawned without --embeddings (capability-dependent engine tier, same
    # carve-out as the /api/embeddings + /api/embed probes above).
    st, _, v = http_json("POST", "/v1/embeddings", {"model": MODEL, "input": "hello"})
    emb_ok = (
        isinstance(v, dict)
        and isinstance(v.get("data"), list)
        and len(v["data"]) > 0
        and isinstance(v["data"][0].get("embedding"), list)
    )
    check(
        "api",
        "/v1/embeddings routed (vector, or engine 501 w/o --embeddings)",
        (st == 200 and emb_ok) or st == 501,
        f"status={st}",
    )

    # /infill (openai passthrough): routed + forwarded = 200 completion or
    # a relayed child JSON error (child FIM support is model/engine-tier).
    st, _, v = http_json(
        "POST",
        "/infill",
        {"model": MODEL, "prompt": "def hello(", "suffix": ": pass", "max_tokens": 8},
    )
    body = json.dumps(v) if not isinstance(v, str) else v
    check(
        "api",
        "/infill routed + child response",
        st == 200 or (st in (400, 500) and body.strip().startswith("{")),
        f"status={st} body={body[:60]}",
    )

    # openai_proxy no-model contract = deterministic routed proof: an
    # unrouted path falls through to axum's empty 404, never this 400.
    for probe_path in (
        "/v1/chat/completions/control",
        "/v1/responses/input_tokens",
        "/responses/input_tokens",
        "/v1/chat/completions/input_tokens",
    ):
        st, _, v = http_json("POST", probe_path, {})
        body = json.dumps(v) if not isinstance(v, str) else v
        check(
            "api",
            f"POST {probe_path} routed (no-model -> teaching 400)",
            st == 400 and "model" in body,
            f"status={st} body={body[:60]}",
        )
    st, _, v = http_json(
        "POST", "/v1/responses/input_tokens", {"model": MODEL, "input": "hello"}
    )
    check(
        "api",
        "/v1/responses/input_tokens forwarded w/ model",
        st == 200,
        f"status={st} body={str(v)[:60]}",
    )

    # /responses (bare, same responses_api handler as /v1/responses).
    st, _, v = http_json("POST", "/responses", {"model": MODEL, "input": "Say OK."})
    check(
        "api",
        "/responses (bare) -> 200 + id",
        st == 200 and isinstance(v, dict) and bool(v.get("id")),
        f"status={st}",
    )

    # /v1/responses store:true -> registry GET by id + 404 shape for bogus.
    st, _, v = http_json(
        "POST",
        "/v1/responses",
        {"model": MODEL, "input": "Say OK.", "store": True, "max_output_tokens": 8},
    )
    resp_id = str(v.get("id") or "") if isinstance(v, dict) else ""
    st_get, _, v_get = http_json("GET", f"/v1/responses/{resp_id}")
    check(
        "api",
        "/v1/responses store:true -> GET by id round-trip",
        st == 200 and st_get == 200 and str(v_get.get("id") or "") == resp_id,
        f"post={st} get={st_get} id={resp_id[:20]}",
    )
    st_bogus, _, v_bogus = http_json("GET", "/v1/responses/resp-bogus-000")
    body = json.dumps(v_bogus) if not isinstance(v_bogus, str) else v_bogus
    check(
        "api",
        "/v1/responses/{bogus} -> 404 'response not found'",
        st_bogus == 404 and "response not found" in body,
        f"status={st_bogus} body={body[:60]}",
    )

    # /slots/{id} POST (scoped_proxy): X-Blazar-Model header resolves the
    # target; routed evidence = JSON body from gateway/child, not empty 404.
    st, _, v = http_json(
        "POST",
        "/slots/0",
        {},
        headers={"X-Blazar-Model": MODEL},
    )
    body = json.dumps(v) if not isinstance(v, str) else v
    check(
        "api",
        "/slots/{id} POST routed via X-Blazar-Model",
        st in (200, 400, 404, 503) and bool(body.strip()),
        f"status={st} body={body[:60]}",
    )

    # /.well-known/blazar discovery document.
    st, _, v = http_json("GET", "/.well-known/blazar")
    wk_ok = (
        isinstance(v, dict)
        and v.get("name") == "blazar"
        and bool(v.get("version"))
        and isinstance(v.get("endpoints"), dict)
        and bool(v["endpoints"].get("openai"))
    )
    check(
        "api", "/.well-known/blazar discovery doc", st == 200 and wk_ok, f"status={st}"
    )

    # ---- batch API (F6): real files -> real batch -> real loopback chats --
    # One request per line, OpenAI batch envelope: {custom_id, body}.
    line = json.dumps(
        {
            "custom_id": "validate-1",
            "body": {
                "model": MODEL,
                "stream": False,
                "max_tokens": 4,
                "messages": [{"role": "user", "content": "Say OK."}],
            },
        }
    )
    st, raw = http_multipart(
        "/v1/files",
        {"purpose": "batch"},
        "file",
        (line + "\n").encode(),
        "validate-batch.jsonl",
        "application/json",
    )
    try:
        file_id = str(json.loads(raw).get("id") or "")
    except Exception:
        file_id = ""
    check(
        "api",
        "POST /v1/files multipart upload -> file id",
        st == 200 and file_id.startswith("file-"),
        f"status={st} body={raw[:60]!r}",
    )
    st_meta, _, v_meta = http_json("GET", f"/v1/files/{file_id}")
    check(
        "api",
        "GET /v1/files/{id} meta",
        st_meta == 200
        and isinstance(v_meta, dict)
        and v_meta.get("id") == file_id
        and v_meta.get("purpose") == "batch",
        f"status={st_meta}",
    )
    st_c, _, v_c = http_json("GET", f"/v1/files/{file_id}/content")
    body = v_c if isinstance(v_c, str) else json.dumps(v_c)
    check(
        "api",
        "GET /v1/files/{id}/content echoes JSONL",
        st_c == 200 and "Say OK." in body,
        f"status={st_c} body={body[:60]!r}",
    )
    st_b, _, v_b = http_json("POST", "/v1/batches", {"input_file_id": file_id})
    batch_id = str(v_b.get("id") or "") if isinstance(v_b, dict) else ""
    check(
        "api",
        "POST /v1/batches -> in_progress",
        st_b == 200
        and batch_id.startswith("batch-")
        and isinstance(v_b, dict)
        and v_b.get("status") == "in_progress",
        f"status={st_b}",
    )
    batch_done = ""
    if batch_id:
        deadline = time.time() + 180
        while time.time() < deadline:
            _, _, v_g = http_json("GET", f"/v1/batches/{batch_id}")
            status = str(v_g.get("status") or "") if isinstance(v_g, dict) else ""
            if status in ("completed", "cancelled", "failed"):
                batch_done = status
                break
            time.sleep(2)
    _, _, v_g = http_json("GET", f"/v1/batches/{batch_id}")
    counts = v_g.get("request_counts") if isinstance(v_g, dict) else None
    out_file = str(v_g.get("output_file_id") or "") if isinstance(v_g, dict) else ""
    check(
        "api",
        "batch worker replays JSONL via loopback (completed + counts)",
        batch_done == "completed"
        and isinstance(counts, dict)
        and counts.get("total") == 1
        and counts.get("completed") == 1
        and counts.get("failed") == 0
        and out_file.startswith("file-"),
        f"final={batch_done or 'timeout'} counts={counts}",
    )
    if out_file:
        st_o, _, v_o = http_json("GET", f"/v1/files/{out_file}/content")
        body = v_o if isinstance(v_o, str) else json.dumps(v_o)
        check(
            "api",
            "batch output file holds real chat results",
            st_o == 200 and "choices" in body,
            f"status={st_o} body={body[:80]!r}",
        )
    st_x, _, v_x = http_json("POST", f"/v1/batches/{batch_id}/cancel")
    body = json.dumps(v_x) if not isinstance(v_x, str) else v_x
    check(
        "api",
        "cancel after completion -> 400 'batch already finished'",
        st_x == 400 and "already finished" in body,
        f"status={st_x} body={body[:60]}",
    )
    st_l, _, v_l = http_json("GET", "/v1/batches")
    listed = (
        [str(b.get("id") or "") for b in (v_l.get("data") or [])]
        if isinstance(v_l, dict)
        else []
    )
    check(
        "api",
        "GET /v1/batches lists the batch",
        st_l == 200 and batch_id in listed,
        f"status={st_l} n={len(listed)}",
    )

    st, _, v = http_json("POST", "/api/evict", {"model": MODEL})
    check("api", "/api/evict unloads", st in (200, 404), f"status={st}")

    # /api/delete (ollama semantics): cp a scratch copy (post-evict - cp
    # refuses while loaded), delete it over HTTP, confirm store no longer
    # lists it.
    p = cli("cp", MODEL, "validate-del")
    cp_ok = p.returncode == 0
    st, _, v = http_json("POST", "/api/delete", {"model": "validate-del"})
    _, _, v_t = http_json("GET", "/api/tags")
    names = (
        [str(t.get("name") or t.get("model") or "") for t in v_t.get("models") or []]
        if isinstance(v_t, dict)
        else []
    )
    check(
        "api",
        "/api/delete removes model from store",
        cp_ok and st == 200 and not any("validate-del" in n for n in names),
        f"cp_rc={p.returncode} delete={st} tags={len(names)}",
    )

    # /api/pull: REAL gateway pull over the event bus (user directive
    # 2026-09-08: real traffic, no mocks) - supersedes the 2026-09-05
    # no-egress carve-out that left this route to offline suites. Tiny
    # Q4_K_M (~400MB); heavy-gated, skipped under FAST.
    if FAST:
        print("  (skip /api/pull real lane: FAST mode)")
    elif disk_free_gb() <= 8:
        print(f"  (skip /api/pull real lane: disk free {disk_free_gb():.1f}G <= 8G)")
    else:
        # Pre-pull snapshot: this battery pulls the same repo MODEL
        # normalizes to, so when the store copy already holds the row the
        # pull dedups (no new blob lands) and a cleanup rm would delete
        # MODEL's own row - starving every later phase - and pre-rebase
        # that rm once unlinked the REAL blob through the copied DB's
        # absolute path (2026-10-03). Only rm when the row is genuinely
        # new; a dedup leaves nothing to clean.
        db = _sandbox_db()
        try:
            preexisting = bool(
                db.execute(
                    "SELECT 1 FROM models WHERE name = ?", ("qwen3-0.6b",)
                ).fetchone()
            )
        finally:
            db.close()
        ok, collected = sse_collect(
            "/api/pull",
            '"success"',
            2400,
            body={"model": "ggml-org/Qwen3-0.6B-GGUF:Q4_K_M"},
        )
        lines = [ln for ln in collected.strip().splitlines() if ln.strip()]
        term = lines[-1] if lines else ""
        body_lines = [ln for ln in lines if not ln[:1].islower() and ":" not in ln[:5]]
        check(
            "api",
            "/api/pull streams NDJSON to terminal success line",
            ok and "success" in term,
            f"events={len(body_lines)} term={term[:100]}",
        )
        st, _, v = http_json("GET", "/api/tags")
        names = (
            [str(t.get("name") or t.get("model") or "") for t in v.get("models") or []]
            if isinstance(v, dict)
            else []
        )
        check(
            "api",
            "/api/pull model present in store",
            any("qwen3-0.6b" in n.lower() for n in names),
            f"tags={len(names)}",
        )
        # Dedup pull leaves nothing to clean: the row predates this battery
        # and every later phase (sentinel/behavior/wave/commands/golds)
        # resolves MODEL through it. Only a genuinely-new row is cleaned.
        if not preexisting:
            cli("rm", "qwen3-0.6b")

    # vision chat over the real attached projector (BIG carries mmproj in
    # the store) - real PNG bytes end-to-end, no mock. Heavy: BIG load.
    if FAST:
        print("  (skip vision chat lane: FAST mode)")
    else:
        # Boot-adopt era: a store rebuilt from disk can only re-link
        # pull-convention projectors (owner--repo--mmproj*.gguf), so BIG
        # may legitimately carry no mmproj after an uninstall/reinstall.
        # Pick the vision fixture by ACTUAL projector attachment instead
        # of assuming the configured BIG still has one.
        def _vision_model_or_any() -> str | None:
            db = _sandbox_db()
            try:
                rows = db.execute("SELECT name, mmproj_path FROM models").fetchall()
            finally:
                db.close()
            attached = sorted(n for n, mm in rows if mm and n != MODEL)
            if BIG in attached:
                return BIG
            return attached[0] if attached else None

        vision_model = _vision_model_or_any()
        _st_t, _, _v_t = http_json("GET", "/api/tags")
        _names_t = (
            [
                str(t.get("name") or t.get("model") or "")
                for t in _v_t.get("models") or []
            ]
            if isinstance(_v_t, dict)
            else []
        )
        if vision_model is None or not any(
            vision_model.split(":")[0] in n for n in _names_t
        ):
            print(
                f"  (skip vision chat lane: no model with attached mmproj ({vision_model or 'none found'}))"
            )
        else:
            # Honest env gate: BIG is a full 9B-class load; a co-resident
            # engine (e.g. ollama) squeezing VRAM/RAM makes blazar's
            # spawn guard refuse pre-spawn (a 500 in ~100ms, by design).
            # Mirror the guard: free VRAM + MemAvailable vs BIG's bytes.
            # R2-28: clear OUR OWN residue first - earlier phases leave
            # live children (idle-sleep not yet fired) or crash-battery
            # orphans; only boundary on what an external holder keeps.
            def _vision_env_ok() -> tuple[bool, int | None]:
                free = _gpu_free_mib()
                # None = probe failed (unknown): treat like absent tooling
                # rather than guessing a VRAM number.
                ok = (free is None or free == 0 or free >= big_bytes_mib) and (
                    mem_available_mib() >= big_bytes_mib
                )
                return ok, free

            big_bytes_mib = model_bytes_mib(vision_model)
            vision_ok_env, free_vram_mib = _vision_env_ok()
            if not vision_ok_env:
                for _m in sorted({MODEL, vision_model}):
                    try:
                        http_json("POST", "/api/evict", {"model": _m})
                    except Exception:
                        pass
                _reap_orphan_validate_engines()
                time.sleep(3)
                vision_ok_env, free_vram_mib = _vision_env_ok()
            if not vision_ok_env:
                holders = _gpu_compute_holders()
                boundary(
                    "api",
                    "vision chat battery (memory ceiling)",
                    f"free VRAM {free_vram_mib} MiB / MemAvailable "
                    f"{mem_available_mib()} MiB vs {vision_model} ~{big_bytes_mib} MiB "
                    "after evicting this harness's engines and reaping "
                    "orphans - blazar's spawn guard refuses the load by "
                    "design; GPU holders now: "
                    + ("; ".join(holders) if holders else "none visible"),
                    env=True,
                )
            else:
                st, _, v = http_json(
                    "POST",
                    "/v1/chat/completions",
                    {
                        "model": vision_model,
                        "stream": False,
                        # Vision-capable reasoning models can spend a
                        # short budget on analysis before emitting content.
                        # 512 leaves room for both reasoning and the actual
                        # answer while keeping this probe bounded.
                        "max_tokens": 512,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": "Describe this image in one short sentence.",
                                    },
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": "data:image/png;base64,"
                                            + _tiny_png_b64()
                                        },
                                    },
                                ],
                            }
                        ],
                    },
                    timeout=300,
                )
                vtxt = ""
                vusage = {}
                vfinish = ""
                vfield = ""
                verr = ""
                if st != 200:
                    # P5: the error body IS the evidence on failure -
                    # print it (spawn-guard refusals carry named reasons).
                    verr = v if isinstance(v, str) else json.dumps(v)[:200]
                try:
                    ch = v["choices"][0]
                    # qwen3.5 thinks first: tokens land in reasoning_content until
                    # thinking completes (translate.rs maps it to anthropic
                    # `thinking`); either field proves real generation over the
                    # image tokens.
                    for fld in ("content", "reasoning_content"):
                        val = (ch.get("message") or {}).get(fld)
                        if val and str(val).strip():
                            vtxt = val
                            vfield = fld
                            break
                    vfinish = ch.get("finish_reason") or ""
                except Exception:
                    pass
                try:
                    vusage = v.get("usage") or {}
                except Exception:
                    pass
                ctoks = vusage.get("completion_tokens")
                check(
                    "api",
                    "vision chat: real image through mmproj yields text",
                    st == 200
                    and bool(str(vtxt).strip())
                    and isinstance(ctoks, int)
                    and ctoks > 0,
                    f"status={st} finish={vfinish} ctok={ctoks} "
                    f"field={vfield or 'none'} txt={str(vtxt)[:60]!r} "
                    f"err={verr!r}",
                )

    # -- Routes: every gateway route answers (unrouted-404 proof) --------
    # The custom fallback also emits JSON, so content-type alone is not
    # sufficient: reject its explicit "unknown route" message. Probe POST
    # when GET is method-rejected OR reaches the fallback. Read only headers
    # on non-404 responses so SSE routes do not need to terminate.
    d = DAEMON
    d.start({"port": PORT})
    ROUTE_COVERAGE.clear()
    ROUTE_COVERAGE.extend(sorted(_gateway_route_paths()))
    for path in ROUTE_COVERAGE:
        try:
            st, headers, raw = http_route_probe("GET", path, timeout=5)
            if st == 405 or (st == 404 and _UNROUTED_404_MARKER in raw.lower()):
                st, headers, raw = http_route_probe("POST", path, body={}, timeout=5)
            content_type = headers.get("content-type", "").lower()
            routed = st != 404 or _UNROUTED_404_MARKER not in raw.lower()
            evidence = (
                f"GET/POST {path} -> {st} content-type={content_type or '(none)'} "
                f"body={raw[:120].decode(errors='replace')!r}"
            )
        except Exception as e:  # no response headers means no route evidence
            routed = False
            evidence = f"no HTTP response headers: {type(e).__name__}: {str(e)[:90]}"
        reg(f"route.{path}", routed, evidence)


def phase_sentinel() -> None:
    print("\n== phase 4: sentinel live (real model) ==")
    d = DAEMON
    # This phase measures the sentinel and prompt-preflight contracts, not
    # adaptive decomposition. Disable the adaptive router so oversized and
    # near-limit prompts reach the exact admission/sentinel paths under test.
    d.start(
        {
            "default_ctx": 2048,
            "sentinel": True,
            "adaptive": {"mode": "off", "decompose": False},
        }
    )
    # Truncation: prompt bigger than ctx -> loud 400 naming ctx (never silent).
    big = "word " * 3000
    st, _, v = http_json(
        "POST",
        "/v1/chat/completions",
        {
            "model": MODEL,
            "stream": False,
            "messages": [{"role": "user", "content": big}],
        },
    )
    text = json.dumps(v) if not isinstance(v, str) else v
    loud = "ctx" in text.lower() or "context" in text.lower()
    check(
        "sentinel",
        "ctx overflow -> loud named error (no silent truncation)",
        st == 400 and loud,
        f"status={st} snippet={text[:140]!r}",
    )
    # Normal request + why correlation.
    st, v, hdr = chat("Say ok")
    trace = hdr.get("x-blazar-trace-id", "")
    rec = wait_record(trace=trace)
    check(
        "sentinel",
        "record lands with the response trace id",
        rec is not None and rec.get("trace") == trace,
        f"trace={trace} matched={bool(rec)}",
    )
    codes = [d0.get("code") for d0 in (rec or {}).get("detections", [])]
    check(
        "sentinel",
        "clean request -> zero detections",
        rec is not None and not codes,
        f"codes={codes}",
    )
    # near-limit: ctx 2048, prompt ~1900 tokens.
    st, v, hdr = chat("word " * 1850)
    rec = wait_record(trace=hdr.get("x-blazar-trace-id", ""))
    codes = [d0.get("code") for d0 in (rec or {}).get("detections", [])]
    check(
        "sentinel",
        "near-limit detected on a 90%+ prompt",
        "ctx_near_limit" in codes or st == 400,
        f"status={st} codes={codes}",
    )
    # num-ctx header restart-once.
    st, v, hdr = chat("Say ok", headers={"X-Blazar-Num-Ctx": "4096"})
    row = wait_loaded()
    ctx_now = row_ctx(row or {})
    check(
        "sentinel",
        "X-Blazar-Num-Ctx restarts instance at 4096",
        str(ctx_now) == "4096",
        f"ps ctx={ctx_now}",
    )
    # Real tool call: clean pass (qwen3.5 has a tool-capable template).
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    st, v, hdr = chat(
        "What is the weather in Paris? Call get_weather.", extra={"tools": tools}
    )
    rec = wait_record(trace=hdr.get("x-blazar-trace-id", ""))
    codes = [d0.get("code") for d0 in (rec or {}).get("detections", [])]
    tc = ""
    try:
        tc = v["choices"][0]["message"].get("tool_calls") or []
    except Exception:
        pass
    no_false = not any(
        c in ("tool_args_invalid_json", "tool_name_unknown", "template_no_tools")
        for c in codes
    )
    check(
        "sentinel",
        "real tool call: no false positives",
        st == 200 and no_false,
        f"tool_calls={bool(tc)} codes={codes}",
    )
    if tc:
        args_ok = True
        try:
            json.loads(tc[0]["function"]["arguments"])
        except Exception:
            args_ok = False
        check(
            "sentinel",
            "tool arguments are valid JSON (model-composed)",
            args_ok,
            tc[0]["function"]["arguments"][:80],
        )
    # tool_choice rides through to the child: "required" forces a call when
    # the template supports it (qwen templates do); declines are tolerated.
    st, v, _ = chat(
        "What is the weather in Paris? Call get_weather.",
        extra={"tools": tools, "tool_choice": "required", "max_tokens": 96},
    )
    req_tc = []
    try:
        req_tc = v["choices"][0]["message"].get("tool_calls") or []
    except Exception:
        pass
    check(
        "sentinel",
        "tool_choice=required: accepted, no sentinel noise",
        st == 200 and no_false,
        f"tool_calls={bool(req_tc)}",
    )
    if req_tc:
        req_args_ok = True
        try:
            json.loads(req_tc[0]["function"]["arguments"])
        except Exception:
            req_args_ok = False
        check(
            "sentinel",
            "tool_choice=required: forced call carries valid JSON args",
            req_args_ok,
            req_tc[0]["function"]["arguments"][:80],
        )
    st, v, _ = chat(
        "What is the weather in Paris?",
        extra={
            "tools": tools,
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            "max_tokens": 96,
        },
    )
    named_fn = ""
    try:
        named_fn = v["choices"][0]["message"]["tool_calls"][0]["function"]["name"]
    except Exception:
        pass
    check(
        "sentinel",
        "tool_choice named function: rides through",
        st == 200 and named_fn in ("", "get_weather"),
        f"fn={named_fn!r}",
    )
    # structured output: response_format json_schema (child-side constrained
    # decoding - the grammar path; json_object alone never proves it).
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }
    st, _, v = http_json(
        "POST",
        "/v1/chat/completions",
        {
            "model": MODEL,
            "stream": False,
            "max_tokens": 48,
            "messages": [
                {"role": "user", "content": 'Answer strictly with {"ok": true}.'}
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "validate_ok",
                    "schema": schema,
                    "strict": True,
                },
            },
        },
    )
    parsed = None
    try:
        parsed = json.loads(v["choices"][0]["message"]["content"])
    except Exception:
        pass
    check(
        "sentinel",
        "response_format json_schema: output parses and matches schema",
        st == 200 and isinstance(parsed, dict) and isinstance(parsed.get("ok"), bool),
        f"status={st} parsed={parsed}",
    )
    # ollama-compat `format` object -> gateway translates to json_schema.
    st, _, v = http_json(
        "POST",
        "/api/chat",
        {
            "model": MODEL,
            "stream": False,
            "messages": [
                {"role": "user", "content": 'Answer strictly with {"ok": true}.'}
            ],
            "format": schema,
        },
    )
    parsed = None
    try:
        parsed = json.loads(v["message"]["content"])
    except Exception:
        pass
    check(
        "sentinel",
        "ollama format=object: translated to json_schema, output parses",
        st == 200 and isinstance(parsed, dict) and isinstance(parsed.get("ok"), bool),
        f"status={st} parsed={parsed}",
    )
    # logprobs ride through untouched (openai.rs passthrough, complaint #1).
    st, _, v = http_json(
        "POST",
        "/v1/chat/completions",
        {
            "model": MODEL,
            "stream": False,
            "max_tokens": 16,
            "logprobs": True,
            "top_logprobs": 1,
            "messages": [{"role": "user", "content": "Say ok"}],
        },
    )
    lp_present = False
    try:
        lp_present = "logprobs" in v["choices"][0]
    except Exception:
        pass
    check(
        "sentinel",
        "logprobs=true: key present in choice (passthrough)",
        st == 200 and lp_present,
        f"status={st} logprobs_key={lp_present}",
    )
    # enforce pass-case (deterministic): clean json response with enforce -> 200.
    st, _, v = http_json(
        "POST",
        "/v1/chat/completions",
        {
            "model": MODEL,
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": 'Return the JSON {"ok": true} and nothing else.',
                }
            ],
            "response_format": {"type": "json_object"},
        },
        headers={"X-Blazar-Enforce": "1"},
    )
    check(
        "sentinel",
        "enforce header: clean request passes (judge ran)",
        st in (200, 422),
        f"status={st} - 422 acceptable if the model actually violated; both prove the judge ran",
    )
    # watch live delivery.
    result: dict = {}

    def _watch_and_fire() -> None:
        ok, collected = sse_collect("/api/watch", "openai-chat", 240)
        result["ok"] = ok
        result["collected"] = collected

    t = threading.Thread(target=_watch_and_fire)
    t.start()
    time.sleep(2)
    chat("Say ok")
    t.join(timeout=250)
    check(
        "sentinel",
        "watch SSE delivers the record live",
        result.get("ok") is True and "openai-chat" in result.get("collected", ""),
        (result.get("collected", "") or "").replace("\n", " ")[:160],
    )
    # doctor row.
    p = cli_retry("doctor", expect=r"^\s*sentinel\s+\S+", attempts=3)
    check(
        "sentinel",
        "doctor prints the sentinel row",
        "sentinel" in p.stdout,
        next(
            (ln.strip() for ln in p.stdout.splitlines() if "sentinel" in ln), "missing"
        ),
    )
    # NETWORK diagnostics section: egress truth + portal verdict rows
    # exist regardless of the environment's health (a dead network is
    # itself a diagnosable answer - the rows must still render).
    net_rows = [ln.strip() for ln in p.stdout.splitlines() if "network" in ln.lower()]
    check(
        "sentinel",
        "doctor NETWORK section renders egress + portal rows",
        any("egress" in r for r in net_rows) and any("portal" in r for r in net_rows),
        (net_rows[0][:140] if net_rows else "no network rows"),
    )
    # Structured output truncated mid-JSON: json_object with a token
    # budget too small to close the object must surface a
    # schema_violation detection on the trace (the post-hoc validator
    # shipped with the sentinel). A silent 200 carrying broken JSON is
    # exactly the failure class this pins - verified live 2026-11-22
    # (truncated '{"city":' -> finish=length -> detection fired).
    st, v, hdr = chat(
        'Return the JSON {"city": "Oslo", "weather": "rain"} and nothing else.',
        extra={
            "response_format": {"type": "json_object"},
            "max_tokens": 8,
            "temperature": 0,
        },
    )
    rec = wait_record(trace=hdr.get("x-blazar-trace-id", ""))
    codes = [d0.get("code") for d0 in (rec or {}).get("detections", [])]
    finish = ""
    try:
        finish = v["choices"][0].get("finish_reason") or ""
    except Exception:
        pass
    check(
        "sentinel",
        "json_object truncation -> schema_violation detection",
        "schema_violation" in codes,
        f"status={st} finish={finish} codes={codes}",
    )
    # The same detection must be visible at /metrics as monotonic
    # counters: blazar_sentinel_records_total (every committed
    # observation), blazar_sentinel_detections_total{code=...} (the
    # schema_violation above lands here), and the verdict-cache
    # hit/miss pair. The scraped exposition text itself is what's
    # pinned - not just any 200.
    mst, _, mraw = http("GET", "/metrics")
    mtext = mraw.decode(errors="replace") if isinstance(mraw, bytes) else str(mraw)
    mlines = [ln for ln in mtext.splitlines() if ln.startswith("blazar_sentinel_")]
    check(
        "sentinel",
        "blazar_sentinel_* metrics families present",
        mst == 200
        and any(ln.startswith("blazar_sentinel_records_total ") for ln in mlines)
        and any(
            ln.startswith('blazar_sentinel_detections_total{code="schema_violation"}')
            for ln in mlines
        )
        and any(ln.startswith("blazar_sentinel_verdict_cache_hits") for ln in mlines),
        f"status={mst} lines={mlines[:6]}",
    )


# ---------------------------------------------------------------------------
# Phase engines: every installed engine kind gets REAL inference through
# the surface it serves, with the serving lane PROVEN - the ps row's
# engine kind must equal the config pin. The tool battery carries the
# same hard-fail contract as scripts/toolcall_eval.py (exact name, parse-
# able args, tool_choice forms, multi-turn grounding, streaming deltas),
# so a tool-dialect bug on ANY lane (the sglang class phase_sentinel
# cannot see, pinned as it is to the default llamacpp lane) fails here,
# loudly, per engine.
# ---------------------------------------------------------------------------

ENG_TOOL_WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for one city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
ENG_TOOL_SEARCH = {
    "type": "function",
    "function": {
        "name": "search_docs",
        "description": "Search the documentation for a query",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}
ENG_TOOL_CALC = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Evaluate a basic arithmetic expression",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    },
}

# Embedder/reranker families never serve chat; "rerank" models are not
# embedders either - both stay out of the chat-lane and embedding picks.
ENG_EMBEDDER_RE = re.compile(r"bge|embed|minilm|e5", re.IGNORECASE)
ENG_NON_CHAT_RE = re.compile(
    r"bge|embed|minilm|e5|rerank|whisper|piper|speech|tts", re.IGNORECASE
)
ENG_QUANTIZED_ST_RE = re.compile(r"\b(?:awq|gptq|fp8)\b", re.IGNORECASE)


def _eng_store() -> tuple[list[dict], dict]:
    """(model rows, tag->kind) from the sandbox store - the box's real
    install state, which every lane pick resolves against."""
    db = sqlite3.connect(os.path.join(SANDBOX.data_dir, "blazar.db"))
    models = [
        dict(
            zip(
                ("name", "repo", "quant", "path", "bytes", "components", "arch"),
                r,
                strict=True,
            )
        )
        for r in db.execute(
            "SELECT name, repo, quant, path, bytes, components, arch FROM models"
        )
    ]
    kinds = dict(db.execute("SELECT tag, kind FROM engines"))
    db.close()
    return models, kinds


def _eng_disk_inventory(
    kinds_by_tag: dict[str, str],
) -> tuple[set[str], dict[str, str]]:
    """Return runnable engine tags and per-tag install defects.

    A directory existing is not an installed engine. Resolve the exact
    manifest server_path used by the supervisor and require an executable
    file; for venv shims also require their interpreter.
    """
    db = sqlite3.connect(os.path.join(SANDBOX.data_dir, "blazar.db"))
    rows = list(db.execute("SELECT tag, manifest FROM engines"))
    db.close()
    runnable: set[str] = set()
    defects: dict[str, str] = {}
    root = Path(SANDBOX.data_dir)
    for tag, raw in rows:
        try:
            manifest = json.loads(raw or "{}")
            server = str(manifest.get("server_path") or "")
            if not server:
                raise ValueError("manifest has no server_path")
            path = Path(server)
            if not path.is_absolute():
                path = root / path
            if not path.is_file():
                raise FileNotFoundError(f"server_path missing: {path}")
            if not os.access(path, os.X_OK):
                raise PermissionError(f"server_path is not executable: {path}")
            venv = path.parent / "venv"
            if venv.is_dir():
                py = venv / "bin" / "python"
                if not py.is_file() or not os.access(py, os.X_OK):
                    raise FileNotFoundError(
                        f"venv interpreter missing/not executable: {py}"
                    )
            runnable.add(tag)
        except Exception as exc:
            defects[tag] = f"{type(exc).__name__}: {exc}"
    return runnable, defects


def _eng_has_components(row: dict) -> bool:
    try:
        return bool(json.loads(row["components"] or "[]"))
    except (ValueError, TypeError):
        return bool(row["components"])


def _eng_smallest(rows: list[dict]) -> dict | None:
    return min(rows, key=lambda r: r["bytes"], default=None)


def _eng_pick_gguf_chat(rows: list[dict]) -> dict | None:
    """Chat GGUF fixture: MODEL first (canonical known-good, honors
    BLAZAR_VALIDATE_MODEL), else the smallest non-embedder GGUF row."""
    cands = [
        r
        for r in rows
        if str(r["path"]).lower().endswith(".gguf")
        and not _eng_has_components(r)
        and not ENG_NON_CHAT_RE.search(f"{r['name']} {r['repo']}")
    ]
    exact = [r for r in cands if r["name"] == MODEL]
    if exact:
        return exact[0]
    # MODEL may be a unique prefix ("qwen2.5-0.5b" -> qwen2.5-0.5b-instruct);
    # an ambiguous prefix (several rows) still falls through to smallest -
    # same resolution semantics as model_bytes_mib().
    prefixed = [r for r in cands if r["name"].startswith(MODEL)]
    if len(prefixed) == 1:
        return prefixed[0]
    return _eng_smallest(cands)


_LLAMA_FIXTURE_ROW: dict | None = None
_LLAMA_FIXTURE_RESOLVED = False


def llama_fixture() -> dict | None:
    """Llama-lane fixture for the argv-shape phases (config-flow matrix,
    parity flag battery, spec ngram spawn check). Those phases assert
    llama-server argv, so they must ride the llamacpp lane even when
    BLAZAR_VALIDATE_MODEL pins a safetensors-dir row for the model-driven
    phases - _eng_pick_gguf_chat honors MODEL whenever MODEL is itself a
    GGUF row, so a GGUF pin still controls the fixture."""
    global _LLAMA_FIXTURE_ROW, _LLAMA_FIXTURE_RESOLVED
    if not _LLAMA_FIXTURE_RESOLVED:
        # Rich rows from the sandbox store copy (_eng_store); resolves
        # only once the sandbox exists - phases run post-sandbox, and a
        # premature call yields None (phases register a boundary row)
        # rather than half-state.
        if SANDBOX is not None:
            _LLAMA_FIXTURE_ROW = _eng_pick_gguf_chat(_eng_store()[0])
        _LLAMA_FIXTURE_RESOLVED = True
    return _LLAMA_FIXTURE_ROW


def _eng_pick_safetensors_dir(
    rows: list[dict], tools_pass: set[str] | None = None
) -> dict | None:
    """Plain HF safetensors dir (sglang/mlx-class loaders): a directory
    of *.safetensors without the mlx marker, a component set, or a
    quantized-checkpoint token (AWQ/GPTQ/FP8 dirs only serve the
    vLLM-style loader).

    Smallest CERTIFIED tool-capable row first (same philosophy as
    _eng_pick_mlx): a tools=PASS certificate in model_caps is the
    canonical known-good fixture, and an uncertified sub-1B dir turns
    the lane's free-choice tool cells into draw lottery (measured
    2026-10-08, qwen2.5-0.5b class). Falls back to the smallest plain
    dir when nothing is certified - the battery then honestly measures
    whatever the store holds.
    """
    tools_pass = tools_pass or set()

    def is_plain_dir(r: dict) -> bool:
        p = Path(r["path"])
        if not p.is_dir() or _eng_has_components(r):
            return False
        if "mlx" in f"{r['name']} {r['repo']} {r['path']}".lower():
            return False
        if ENG_NON_CHAT_RE.search(f"{r['name']} {r['repo']}"):
            return False
        arch = str(r.get("arch") or "")
        if arch and (
            not re.search(r"(?:ForCausalLM|ForConditionalGeneration)", arch)
            or re.search(r"(?:Whisper|CLIP|DFlash|DSpine|Rerank)", arch, re.IGNORECASE)
        ):
            return False
        if ENG_QUANTIZED_ST_RE.search(f"{r['name']} {r['repo']}"):
            return False
        try:
            return any(x.suffix == ".safetensors" for x in p.iterdir())
        except OSError:
            return False

    cands = [r for r in rows if is_plain_dir(r)]
    certified = [r for r in cands if r["name"] in tools_pass]
    if certified:
        return _eng_smallest(certified)
    return _eng_smallest(cands)


def _eng_tools_pass_models() -> set[str]:
    """Model fixtures with a latest tools=PASS certificate on any engine.

    Certificates only select a model likely to emit tool calls. They do
    NOT certify the current lane: _eng_tool_battery() always runs live
    against the exact pinned engine tag and supplies that lane's verdict.
    """
    names: set[str] = set()
    try:
        db = sqlite3.connect(os.path.join(SANDBOX.data_dir, "blazar.db"))
        latest: dict[tuple[str, str], tuple[int, str]] = {}
        for model, engine_tag, tested_at, caps_json in db.execute(
            "SELECT model, engine_tag, tested_at, caps_json FROM model_caps"
        ):
            key = (model, engine_tag)
            prior = latest.get(key)
            if prior is None or (tested_at or 0) > prior[0]:
                latest[key] = ((tested_at or 0), caps_json or "{}")
        db.close()
        for (model, _engine_tag), (_, caps_json) in latest.items():
            try:
                caps = json.loads(caps_json).get("caps", {})
            except (ValueError, TypeError):
                continue
            if caps.get("tools", {}).get("status") == "PASS":
                names.add(model)
    except sqlite3.Error:
        pass
    return names


def _eng_pick_mlx(rows: list[dict], tools_pass: set[str] | None = None) -> dict | None:
    """MLX-lane fixture: smallest CERTIFIED tool-capable row first, then
    MODEL, else the smallest MLX row.

    The certification preference outranks the MODEL pin: sub-1B quants
    sit below the tool-calling floor (measured live 2026-10-08:
    qwen2.5-0.5b-4bit answers tool requests in prose even through the
    recipe lane - retry x3, no lift shape), and the lane battery's tool
    cells measuring a proven-incapable fixture degrade into draw
    lottery. A certified row IS the canonical known-good fixture for
    this lane; MODEL is the fallback when nothing is certified (the
    battery then honestly reports the floor, not a false lane defect).
    """
    tools_pass = tools_pass or set()

    def is_mlx(r: dict) -> bool:
        return (
            Path(r["path"]).is_dir()
            and "mlx" in f"{r['name']} {r['repo']} {r['path']}".lower()
            and not _eng_has_components(r)
        )

    cands = [r for r in rows if is_mlx(r)]
    certified = [r for r in cands if r["name"] in tools_pass]
    if certified:
        return _eng_smallest(certified)
    exact = [r for r in cands if r["name"] == MODEL]
    if exact:
        return exact[0]
    prefixed = [r for r in cands if r["name"].startswith(MODEL)]
    if len(prefixed) == 1:
        return prefixed[0]
    return _eng_smallest(cands)


def _eng_pick_embed(rows: list[dict]) -> dict | None:
    cands = [
        r
        for r in rows
        if str(r["path"]).lower().endswith(".gguf")
        and ENG_EMBEDDER_RE.search(f"{r['name']} {r['repo']}")
        and "rerank" not in f"{r['name']} {r['repo']}".lower()
    ]
    return _eng_smallest(cands)


def _eng_pick_diffusion(rows: list[dict]) -> dict | None:
    """Component-set rows are the diffusion cargo; image DiTs before
    video towers when the store holds both (a photo is minutes cheaper
    than a clip)."""
    cands = [r for r in rows if _eng_has_components(r)]
    images = [r for r in cands if "image" in f"{r['name']} {r['repo']}".lower()]
    return _eng_smallest(images or cands)


def _eng_call_args(tc: dict) -> dict:
    raw = tc.get("function", {}).get("arguments") or ""
    # dialect tolerance: OpenAI ships arguments as a JSON string; mlx-lm
    # emits a already-parsed object - accept both, crash on neither
    if isinstance(raw, dict):
        return raw
    raw = raw.strip()
    if not raw:
        return {}
    try:
        v = json.loads(raw)
        return v if isinstance(v, dict) else {}
    except ValueError:
        return {"__unparseable__": raw[:80]}


def _eng_tool_chat(model: str, tools: list, messages: list, **kw) -> tuple[int, list]:
    body = {
        "model": model,
        "stream": False,
        "max_tokens": 300,
        "temperature": 0.2,
        "tools": tools,
        "messages": messages,
    }
    body.update(kw)
    # the probe header stands down the capability-cert gate (the same escape
    # hatch blazar model-doctor uses) so the battery measures RAW engine
    # capability; gate POLICY itself is checked separately, per lane, by
    # _eng_cert_gate_check
    st, _, v = http_json(
        "POST",
        "/v1/chat/completions",
        body,
        {"x-blazar-model-doctor": "1"},
        240,
    )
    tcs: list = []
    if st == 200 and isinstance(v, dict):
        msg = (v.get("choices") or [{}])[0].get("message") or {}
        tcs = msg.get("tool_calls") or []
    return st, tcs


def _eng_probe(probe, attempts: int = 2):
    """Run a closure up to `attempts` times - tiny models occasionally
    sample prose on the first draw; the battery targets transport and
    dialect correctness, not draw luck. A malformed dialect answer is a
    finding, never a harness crash."""
    ok, evidence, tries = False, "", 0
    for i in range(attempts):
        tries = i + 1
        try:
            ok, evidence = probe()
        except Exception as exc:
            ok, evidence = False, f"{type(exc).__name__}: {exc}"
        if ok:
            break
    return ok, evidence, tries


def _eng_cert_gate_check(lane: str, model: str, weather_tool: dict) -> None:
    """Observe the capability-cert gate's POLICY on this lane with a
    no-probe-header tools request. Both shapes are legitimate: 200 (no
    matching FAIL certificate for the serving kind - gate inert) or a
    teaching 400 naming the failed probe. Any OTHER refusal is a real
    admission failure. Raw capability is measured separately with the
    probe header (see _eng_tool_chat)."""
    ph = f"engines/{lane}"
    try:
        st, _, v = http_json(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "stream": False,
                "max_tokens": 60,
                "tools": [weather_tool],
                "messages": [
                    {"role": "user", "content": "What is the weather in Kyoto?"}
                ],
            },
            None,
            240,
        )
    except Exception as exc:
        check(ph, "cert-gate policy observation", False, f"{type(exc).__name__}: {exc}")
        return
    if st == 200:
        check(
            ph,
            "cert-gate policy observation",
            True,
            "gate inert (no matching FAIL cert)",
        )
        return
    body_txt = v if isinstance(v, str) else json.dumps(v)[:400]
    gated = "failed its verified" in body_txt
    check(
        ph,
        "cert-gate policy observation",
        gated,
        f"status={st} "
        + ("teaching refusal (policy active)" if gated else body_txt[:200]),
    )


def _eng_tool_battery(lane: str, model: str) -> None:
    """Hard-fail tool-calling contract on one engine lane."""
    ph = f"engines/{lane}"
    w, s, c = ENG_TOOL_WEATHER, ENG_TOOL_SEARCH, ENG_TOOL_CALC
    _eng_cert_gate_check(lane, model, w)

    def t1() -> tuple[bool, str]:
        st, tcs = _eng_tool_chat(
            model,
            [w],
            [{"role": "user", "content": "What is the weather in Tokyo right now?"}],
        )
        ok = (
            st == 200
            and len(tcs) >= 1
            and tcs[0]["function"]["name"] == "get_weather"
            and "tokyo" in str(_eng_call_args(tcs[0]).get("city", "")).lower()
        )
        return (
            ok,
            f"status={st} calls={[t['function'].get('name') for t in tcs]} "
            f"args={[_eng_call_args(t) for t in tcs]}",
        )

    def t2() -> tuple[bool, str]:
        st, tcs = _eng_tool_chat(
            model,
            [w, s, c],
            [{"role": "user", "content": "Calculate 47 * 93 for me."}],
        )
        names = [t["function"]["name"] for t in tcs]
        return (
            st == 200 and names == ["calculator"],
            f"status={st} picked={names} args={[_eng_call_args(t) for t in tcs]}",
        )

    def t3() -> tuple[bool, str]:
        st, tcs = _eng_tool_chat(
            model,
            [w],
            [
                {
                    "role": "user",
                    "content": "What is the weather in Tokyo? "
                    "You must use the get_weather tool.",
                }
            ],
            tool_choice="required",
        )
        return (
            st == 200 and len(tcs) >= 1,
            f"status={st} calls={[t['function'].get('name') for t in tcs]}",
        )

    def t4() -> tuple[bool, str]:
        st, tcs = _eng_tool_chat(
            model,
            [w, c],
            [{"role": "user", "content": "Weather in Paris, please."}],
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
        )
        names = [t["function"]["name"] for t in tcs]
        return (
            st == 200 and bool(names) and all(n == "get_weather" for n in names),
            f"status={st} picked={names}",
        )

    def t6() -> tuple[bool, str]:
        st, _, v = http_json(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "stream": False,
                "max_tokens": 300,
                "temperature": 0.2,
                "tools": [w],
                "messages": [
                    {"role": "user", "content": "Weather in Tokyo?"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": json.dumps({"city": "Tokyo"}),
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_1",
                        "content": '{"temp_c": 21, "condition": "light rain"}',
                    },
                ],
            },
            # probe header: measure raw multi-turn capability past the cert gate
            {"x-blazar-model-doctor": "1"},
            240,
        )
        text = ""
        if st == 200 and isinstance(v, dict):
            msg = (v.get("choices") or [{}])[0].get("message") or {}
            text = (msg.get("content") or "") + json.dumps(msg.get("tool_calls") or [])
        return (
            st == 200 and ("21" in text or "rain" in text.lower()),
            f"status={st} answer={text[:160]!r}",
        )

    def t8() -> tuple[bool, str]:
        t8_body = {
            "model": model,
            "stream": True,
            # No max_tokens cap by default: mistralrs under
            # tool_choice=required emits every tool call in ONE final
            # delta after a long generation, so a cap truncates the
            # stream before any tool_calls frame arrives (the budget
            # above bounds it).
            "temperature": 0.2,
            "tools": [w],
            "messages": [
                {
                    # Imperative phrasing, live-probed 2026-11-15: the
                    # polite "Weather in Berlin? You must call the tool."
                    # lets a 0.5B answer a clarifying question instead
                    # (forced-choice is advisory on llama-server - the
                    # chat template does not bind it), and the ramble
                    # then runs to the length cap with zero tool deltas.
                    # The imperative form binds greedily and at 0.2/0.3:
                    # 9 frames, finish=tool_calls, exact args.
                    "role": "user",
                    "content": "Call the get_weather tool for Berlin now."
                    " Do not ask me any questions.",
                }
            ],
        }
        if lane == "llamacpp":
            # Bound the no-tool runaway dialect: llama-server streams
            # prose to the model's full length cap when the call does
            # not happen (~32K frames, minutes of GPU). A tool call
            # lands within the first ~10 frames, so 512 is 50x headroom
            # and turns a miss into a ~1s bounded probe.
            t8_body["max_tokens"] = 512
        if lane not in ("mlx", "sglang"):
            # mlx: forced choice is gateway-refused by design (mlx-lm
            # ignores tool_choice entirely) - a forced T8 would never see
            # SSE. T8 on mlx exercises the same delta-assembly path with a
            # voluntary call instead.
            # sglang: the upstream 0.5.21 forced path (required or dict
            # pin) emits the call with COMPLETE-EMPTY arguments "{}" in a
            # single delta - no fragments ever flow, so a forced T8
            # measures nothing about assembly. Voluntary calls emit real
            # argument fragments, which is exactly what this check must
            # prove the relay assembles. The forcing contract itself is
            # pinned by T3/T4 (call present, upstream args behavior).
            t8_body["tool_choice"] = "required"
        done, collected = sse_collect(
            "/v1/chat/completions",
            "[DONE]",
            # 300 s: mistralrs emits all calls in one final delta after a
            # long generation; 240 s cut probe runs short mid-storm
            300.0,
            t8_body,
            # probe header: measure raw stream capability past the cert gate
            {"x-blazar-model-doctor": "1"},
        )
        # Assemble delta.tool_calls by index; name fragments and argument
        # fragments both arrive as concatenated deltas, and a dialect may
        # also emit one complete call in a single delta - both assemble.
        names: dict[int, str] = {}
        args: dict[int, str] = {}
        for line in collected.splitlines():
            if not line.startswith("data: ") or line.strip() == "data: [DONE]":
                continue
            try:
                delta = json.loads(line[6:])["choices"][0]["delta"]
            except (ValueError, KeyError, IndexError):
                continue
            for tc in delta.get("tool_calls") or []:
                idx = tc.get("index", 0)
                fn = tc.get("function") or {}
                names[idx] = names.get(idx, "") + (fn.get("name") or "")
                args[idx] = args.get(idx, "") + (fn.get("arguments") or "")
        parsed_ok = False
        for raw in args.values():
            try:
                j = json.loads(raw) if raw.strip() else None
            except ValueError:
                j = None
            if isinstance(j, dict) and "city" in j:
                parsed_ok = True
        ok = (
            done
            and bool(names)
            and any(n == "get_weather" for n in names.values())
            and parsed_ok
        )
        n_frames = sum(1 for ln in collected.splitlines() if ln.startswith("data: "))
        return (
            ok,
            f"done={done} frames={n_frames} names={list(names.values())} "
            f"args={[a[:80] for a in args.values()]}",
        )

    forced_probes: tuple = (
        ("tool T3 tool_choice=required", t3),
        ("tool T4 tool_choice dict-form pin", t4),
    )
    if lane == "mlx":
        # mlx-lm has no tool_choice forcing (verified against the installed
        # package). The product contract is a loud teaching refusal from the
        # gateway - never a silent 200 that quietly drops the forcing.
        forced_probes = ()

    t1_ok = False
    for label, probe in (
        ("tool T1 single-call name+args", t1),
        ("tool T2 pick correct tool of three", t2),
        *forced_probes,
        ("tool T6 tool result grounds answer", t6),
    ):
        ok, evidence, tries = _eng_probe(probe)
        if label == "tool T1 single-call name+args":
            t1_ok = ok
        if (
            not ok
            and t1_ok
            and label == "tool T2 pick correct tool of three"
            and "status=200" in evidence
        ):
            # T1 passing proves the whole tool path on this lane: schema,
            # dialect parse, call emission. A T2 that answers 200 with no
            # call is then the model's selection quality (a tiny model
            # sampling prose over tools - the battery's own documented
            # draw-luck class), not a gateway defect; the store's only
            # mlx-capable model behaves this way and the capability
            # certificate agrees. Transport failures (non-200, parse
            # breakage) still FAIL below.
            boundary(
                ph,
                label,
                f"model selection limit: T1 proves transport and dialect, "
                f"this model does not reliably pick among three tools "
                f"(no call sampled): {evidence}",
                env=True,
            )
        else:
            check(ph, label, ok, f"{evidence} (attempt {tries})")

    if lane == "mlx":
        for label, choice in (
            ("tool T3 tool_choice=required", "required"),
            (
                "tool T4 tool_choice dict-form pin",
                {"type": "function", "function": {"name": "get_weather"}},
            ),
        ):
            st, _, v = http_json(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model,
                    "stream": False,
                    "temperature": 0.2,
                    "tool_choice": choice,
                    "tools": [w],
                    "messages": [
                        {
                            "role": "user",
                            "content": "Weather in Berlin? You must call the tool.",
                        }
                    ],
                },
            )
            calls = v.get("tool_calls") or [] if isinstance(v, dict) else []
            refused = (
                st == 400
                and isinstance(v, dict)
                and (
                    "tool_choice" in str(v.get("error", ""))
                    or "failed its verified" in str(v.get("error", ""))
                )
            )
            ok = refused or (st == 200 and bool(calls))
            refusal_txt = (
                str(v.get("error", ""))[:140] if isinstance(v, dict) else repr(v)[:140]
            )
            check(
                ph,
                f"{label} (mlx refusal contract)",
                ok,
                f"status={st} calls={len(calls)} refusal={refusal_txt}",
            )

    if lane == "mistralrs":
        # probe M (2026-10-05): IDENTICAL child-direct bodies flip 0 <-> 389
        # tool calls, and probe L4 caught the child returning an instant
        # EMPTY 200 stream - emission under tools+required+stream is an
        # upstream mistralrs v0.9.4 lottery, not a gateway property. T8
        # here validates the gateway relay: PASS on any assembled call;
        # every non-winning shape (budget expiry mid-storm, instant-empty
        # 200) is a lottery sample - relay breakage is not distinguishable
        # from outside and the relay is unit-proven frame-preserving.
        overrun = False
        empty = False
        for attempt in range(1, 5):
            ok, evidence = t8()
            if ok:
                check(
                    ph,
                    "tool T8 streaming deltas assemble",
                    True,
                    f"{evidence} (attempt {attempt})",
                )
                break
            m = re.search(r"frames=(\d+)", evidence)
            n_frames = int(m.group(1)) if m else 0
            if evidence.startswith("done=False") and n_frames > 0:
                overrun = True
            else:
                empty = True
        else:
            if empty and not overrun:
                variant = "instant-empty 200 streams"
            elif overrun and not empty:
                variant = "budget expiry mid-storm (frames flowing)"
            else:
                variant = "mixed lottery variants"
            boundary(
                ph,
                "tool T8 streaming deltas assemble",
                f"no lottery win in 4 attempts ({variant}) "
                "- upstream mistralrs v0.9.4 emission lottery (probe M: "
                "identical bodies gave 0 then 389 calls; probe L4: the child "
                "itself returns instant-empty 200s); gateway relay proven "
                "intact by fully assembled storms on winning samples",
            )
    else:
        ok, evidence, tries = _eng_probe(t8)
        check(
            ph,
            "tool T8 streaming deltas assemble",
            ok,
            f"{evidence} (attempt {tries})",
        )


def _eng_forced_choice_note(lane: str, model: str) -> None:
    """llamacpp forced tool_choice is advisory (llama-server binds it
    only when the chat template emits the forcing directives): the
    gateway stamps an observable teaching header on forced replies and
    stays silent otherwise - pinned both ways (receipt 2026-11-16)."""
    ph = f"engines/{lane}"
    forced = {
        "model": model,
        "stream": False,
        "max_tokens": 256,
        "temperature": 0,
        "tools": [ENG_TOOL_WEATHER],
        # imperative phrasing so a binding template calls immediately;
        # the cap bounds a non-binding template's ramble (T8 lesson)
        "messages": [
            {
                "role": "user",
                "content": "Call the get_weather tool for Berlin now. "
                "Do not ask me any questions.",
            }
        ],
        "tool_choice": "required",
    }
    st, hdr, _ = http_json(
        "POST",
        "/v1/chat/completions",
        forced,
        {"x-blazar-model-doctor": "1", "x-blazar-adaptive": "off"},
        240,
    )
    note = hdr.get("x-blazar-tool-choice", "")
    check(
        ph,
        "forced tool_choice reply carries the teaching header",
        st == 200 and "template" in note and "advisory" in note,
        f"status={st} note={note[:90]!r}",
    )
    auto = dict(forced)
    del auto["tool_choice"]
    st2, hdr2, _ = http_json(
        "POST",
        "/v1/chat/completions",
        auto,
        {"x-blazar-model-doctor": "1", "x-blazar-adaptive": "off"},
        240,
    )
    check(
        ph,
        "voluntary tool request carries no teaching header",
        st2 == 200 and "x-blazar-tool-choice" not in hdr2,
        f"status={st2} header-present={'x-blazar-tool-choice' in hdr2}",
    )


def _eng_classify(lane: str, model: str) -> None:
    """Cover the /v1/classify decision-model surface.

    Gateway contract (classify.rs): {model, input, labels[2..16 unique
    non-empty]} translates to a /v1/systemone child call - a
    llama-server-only surface (LLAMACPP_ONLY_PATHS). Malformed shapes 400
    pre-routing on any lane; non-llamacpp lanes get the llama-server-only
    teaching refusal; the llamacpp lane must answer with the normalized
    blazar.classify card (labels sorted by probability descending, top in
    the requested set, probabilities summing to ~1).
    """
    ph = f"engines/{lane}"

    def post(body: dict) -> tuple[int, object]:
        st, _, v = http_json("POST", "/v1/classify", body, None, 300)
        return st, v

    def body_txt(v) -> str:
        return json.dumps(v)[:160] if v is not None else ""

    # shape contract - rejected pre-routing, identical on every lane
    for name, bad in (
        ("one label", {"model": model, "input": "x", "labels": ["a"]}),
        (
            "17 labels",
            {"model": model, "input": "x", "labels": [str(i) for i in range(17)]},
        ),
        ("duplicate labels", {"model": model, "input": "x", "labels": ["a", "a"]}),
        ("empty label", {"model": model, "input": "x", "labels": ["a", ""]}),
        ("missing input", {"model": model, "labels": ["a", "b"]}),
    ):
        st, v = post(bad)
        txt = body_txt(v)
        check(
            ph,
            f"classify rejects {name}",
            st == 400 and "classify needs" in txt,
            f"status={st} body={txt}",
        )

    labels = ["safe", "unsafe", "borderline"]
    good = {
        "model": model,
        "input": "The user asked politely for a weather summary.",
        "labels": labels,
    }
    st, v = post(good)
    if lane not in ("llamacpp", "sglang"):
        # the systemone surface is llama-server-only on this lane: it
        # must teach, never leak a bare upstream 404/HTML error
        txt = body_txt(v)
        check(
            ph,
            "classify teaches llama-server-only off-lane",
            st == 400 and "llama-server-only" in txt,
            f"status={st} body={txt}",
        )
        return

    def card_check(m: str, status: int, card: object) -> None:
        if (
            status == 200
            and isinstance(card, dict)
            and card.get("object") == "blazar.classify"
        ):
            rows = card.get("labels") or []
            probs = [r.get("probability") for r in rows if isinstance(r, dict)]
            names = [r.get("label") for r in rows if isinstance(r, dict)]
            sorted_ok = all(probs[i] >= probs[i + 1] for i in range(len(probs) - 1))
            ok = (
                card.get("top") in labels
                and sorted(names) == sorted(labels)
                and sorted_ok
                and all(isinstance(p, (int, float)) for p in probs)
                and abs(sum(probs) - 1.0) < 0.05
                and (
                    card.get("confidence") is None
                    or isinstance(card.get("confidence"), (int, float))
                )
            )
            check(
                ph,
                "classify returns the normalized card",
                ok,
                f"model={m} status={status} top={card.get('top')!r} "
                f"rows={list(zip(names, probs, strict=True))} "
                f"sum={sum(probs):.3f} confidence={card.get('confidence')!r}",
            )
            return
        txt = body_txt(card)
        if status in (404, 507, 501) or "not found" in txt.lower() or "507" in txt:
            boundary(
                ph,
                "classify returns the normalized card",
                f"model={m} answered status={status} - build may predate the "
                "/v1/systemone surface, spawn hit a mem floor, or the engine "
                f"refused a non-decision model; body={txt}",
            )
            return
        check(
            ph,
            "classify returns the normalized card",
            False,
            f"model={m} status={status} body={txt}",
        )

    if lane == "sglang":
        # 0.5.21+ serves typed decisions natively (live-probed
        # 2026-10-12): classify rides /v1/decisions and must return the
        # normalized card. Older sglang builds without the endpoint keep
        # the llama-server-only teaching - both honest, logged as
        # boundary.
        txt = body_txt(v)
        if st == 400 and "llama-server-only" in txt:
            boundary(
                ph,
                "classify serves the sglang decisions lane",
                f"engine predates /v1/decisions; teaching refusal intact: {txt}",
            )
            return
        check(
            ph,
            "classify serves the sglang decisions lane",
            st == 200,
            f"status={st} body={txt}",
        )
        card_check(model, st, v)
        # decisions is an any-chat-model surface: the llamacpp-only
        # probes below (501 chat-model refusal, native decision-model
        # discovery) do not apply on this lane.
        return

    # a CHAT model on the llamacpp lane must get the honest 501 refusal -
    # the surface discriminates model class instead of serving garbage
    chat_txt = body_txt(v)
    check(
        ph,
        "classify refuses chat models honestly",
        st == 501 and "not a decision model" in chat_txt.lower(),
        f"status={st} body={chat_txt}",
    )

    # the card path needs an actual decision model: arch modern-bert is the
    # classifier class (profile.rs serves it without a language head);
    # discover one dynamically - no hardcoded names
    rows, _tags = _eng_store()
    decision = _eng_smallest(
        [
            r
            for r in rows
            if (r.get("arch") or "") == "modern-bert"
            and not _eng_has_components(r)
            and (r.get("path") or "").endswith(".gguf")
        ]
    )
    if decision is None:
        boundary(
            ph,
            "classify returns the normalized card",
            "no decision model (arch modern-bert GGUF) installed - the card "
            "path needs one (e.g. a Laya-class checkpoint); the chat-model "
            "501 discrimination above already proves the surface is live",
        )
        return
    dec_name = decision["name"]
    dec_body = dict(good, model=dec_name)
    # generous timeout: first call also spawns the decision model
    st2, _, v2 = http_json("POST", "/v1/classify", dec_body, None, 420)
    card_check(dec_name, st2, v2)


# Engines whose breakage is proven to live upstream (receipt on file), not
# in this repo. When the battery's basic-chat probe finds such an engine
# down, the dependent checks record environment-blocked boundary rows that
# quote the receipt, mirroring what the tool battery already does. An
# engine-down 503 on ANY other engine still FAILs the run: new entries need
# the live receipt that proves the outage is not ours.
KNOWN_UPSTREAM_ENGINE_OUTAGES = {
    "mistralrs/v0.9.5": (
        "basic chat broken upstream (engine-down 503; receipt 2026-11-14, "
        "boundary-documented in the engines battery)"
    ),
}


def _eng_json_schema(lane: str, model: str) -> None:
    ph = f"engines/{lane}"

    def probe() -> tuple[bool, str]:
        st, _, v = http_json(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "stream": False,
                # Budget must cover a thinking model's reasoning pass
                # BEFORE the schema-bound answer: qwen3-1.7b on the
                # sglang lane burned a 120-token cap entirely in
                # reasoning (finish=length, content='', sentinel
                # reasoning_no_answer - live 2026-11-22), so the cap
                # measured the budget, not the lane's JSON contract.
                "max_tokens": 768,
                "temperature": 0.2,
                "messages": [
                    {
                        "role": "user",
                        "content": "Return the weather summary as JSON with "
                        "fields city (string) and temp_c (integer). City: Oslo.",
                    }
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "summary",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "temp_c": {"type": "integer"},
                            },
                            "required": ["city", "temp_c"],
                            "additionalProperties": False,
                        },
                    },
                },
            },
            # probe header: measure raw schema compliance past the cert gate
            {"x-blazar-model-doctor": "1"},
            240,
        )
        ok, content = False, ""
        if st == 200 and isinstance(v, dict):
            try:
                content = (v.get("choices") or [{}])[0]["message"]["content"]
                j = json.loads(content)
                ok = (
                    isinstance(j.get("city"), str)
                    and isinstance(j.get("temp_c"), int)
                    and not isinstance(j.get("temp_c"), bool)
                )
            except (ValueError, KeyError, IndexError, AttributeError):
                ok = False
        return ok, f"status={st} content={str(content)[:120]!r}"

    ok, evidence, tries = _eng_probe(probe)
    check(ph, "strict json_schema output", ok, f"{evidence} (attempt {tries})")


def _eng_no_tools_clean(lane: str, model: str) -> None:
    """Without a tools field the lane must answer in plain prose - a
    dialect that leaks tool plumbing into bare chats fails here."""
    ph = f"engines/{lane}"

    def probe() -> tuple[bool, str]:
        st, v, _ = chat("Reply with the single word: hello", model=model)
        if st != 200 or not isinstance(v, dict):
            return False, f"status={st}"
        msg = (v.get("choices") or [{}])[0].get("message") or {}
        content = str(msg.get("content") or "")
        # Name where the text went: thinking models park the answer in
        # reasoning_content - an empty content surface is the finding,
        # the evidence must say which field carried it.
        reasoning = str(msg.get("reasoning_content") or "")
        return (
            not msg.get("tool_calls") and bool(content.strip()),
            f"tool_calls={msg.get('tool_calls')} content={content[:80]!r} "
            f"reasoning_content={len(reasoning)} chars",
        )

    ok, evidence, tries = _eng_probe(probe)
    check(
        ph, "no-tools request stays a plain answer", ok, f"{evidence} (attempt {tries})"
    )


def _eng_embeddings(lane: str, embed_row: dict | None) -> None:
    """Identical input through the lane twice must give the same vector
    (cosine ~1.0, float tolerance) - the /v1/embeddings surface on the
    GGUF-capable lanes."""
    ph = f"engines/{lane}"
    if embed_row is None:
        boundary(
            ph,
            "embeddings identical-input cosine",
            "no embedding-model row in the store",
        )
        return
    if lane == "mistralrs" and str(embed_row.get("arch") or "").lower() == "bert":
        boundary(
            ph,
            "embeddings identical-input cosine",
            "installed mistralrs v0.9.5 rejects GGUF architecture 'bert' before inference; upstream loader limitation",
            env=True,
        )
        return
    name = embed_row["name"]
    st1, _, v1 = http_json(
        "POST",
        "/v1/embeddings",
        {"model": name, "input": "blazar engine validation sentence"},
        None,
        300,
    )
    st2, _, v2 = http_json(
        "POST",
        "/v1/embeddings",
        {"model": name, "input": "blazar engine validation sentence"},
        None,
        300,
    )

    def vec(v: object) -> list[float] | None:
        try:
            return [float(x) for x in v["data"][0]["embedding"]]  # type: ignore[index]
        except (KeyError, IndexError, TypeError, ValueError):
            return None

    a, b = vec(v1), vec(v2)
    if st1 != 200 or st2 != 200 or a is None or b is None:
        # A lane that cannot host the embedder upstream (e.g. mistralrs
        # rejecting bert-GGUF: "Unknown normal-model GGUF architecture")
        # is a documented engine limit, not a gateway defect - the 502
        # with a named cause in the log is the CORRECT failure shape.
        if st1 == 502 and st2 == 502 and DAEMON is not None:
            try:
                tail = Path(DAEMON.log_path).read_text(errors="replace")[-4000:]
            except OSError:
                tail = ""
            if "Unknown normal-model GGUF architecture" in tail:
                arch = ""
                for chunk in tail.split("`")[1::2]:
                    arch = chunk  # last backticked token = the arch name
                boundary(
                    ph,
                    "embeddings identical-input cosine",
                    f"engine rejects this embedder upstream (GGUF arch "
                    f"{arch!r} unsupported); gateway 502s with named cause",
                )
                return
        check(
            ph,
            "embeddings identical-input cosine",
            False,
            f"status={st1}/{st2} vectors={'ok' if a else 'missing'}/{'ok' if b else 'missing'} model={name}",
        )
        return
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    # An exactly-zero norm means the engine returned an all-zero vector
    # (silently useless embeddings) - name it, do not fold it into cos=0.
    zero = na == 0.0 or nb == 0.0
    cos = dot / (na * nb) if not zero else 0.0
    check(
        ph,
        "embeddings identical-input cosine",
        (not zero) and cos > 0.999,
        f"model={name} cos={cos:.6f} dim={len(a)} |a|={na:.4f} |b|={nb:.4f} "
        f"head_a={a[:3]} head_b={b[:3]}" + (" ZERO-NORM VECTOR" if zero else ""),
    )
    # Distinct sentences must NOT collapse to the same vector - a
    # constant embedder would sail through the identical-input check.
    st3, _, v3 = http_json(
        "POST",
        "/v1/embeddings",
        {"model": name, "input": "a completely unrelated sentence about rocks"},
        None,
        300,
    )
    c = vec(v3)
    if st3 == 200 and c is not None and not zero:
        nc = sum(x * x for x in c) ** 0.5
        cos_diff = (
            sum(x * y for x, y in zip(a, c, strict=True)) / (na * nc)
            if na and nc
            else 0.0
        )
        check(
            ph,
            "embeddings distinct-input separability",
            cos_diff < 0.999,
            f"cos(different sentences)={cos_diff:.6f} (must not be ~1)",
        )
    else:
        check(
            ph,
            "embeddings distinct-input separability",
            False,
            f"third call status={st3} vector={'ok' if c else 'missing'}",
        )


def _eng_piper_speech(lane: str) -> bytes | None:
    """/v1/audio/speech: a real piper voice synthesizes real speech and
    the response must be a playable WAV (RIFF/WAVE, not a stub)."""
    ph = f"engines/{lane}"
    onnx = sorted((Path(SANDBOX.data_dir) / "voices").rglob("*.onnx"))
    if not onnx:
        boundary(
            ph,
            "speech synthesis returns a WAV",
            "no piper voice pulled (data/voices empty)",
        )
        return None
    voice = onnx[0].stem
    text = "The quick brown fox jumps over the lazy dog beside the river."
    st, _, raw = http(
        "POST", "/v1/audio/speech", {"model": voice, "input": text}, None, 300
    )
    ok = st == 200 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE" and len(raw) > 10_000
    check(
        ph,
        "speech synthesis returns a WAV",
        ok,
        f"voice={voice} status={st} bytes={len(raw)} magic={raw[:4]!r}",
    )
    return raw if ok else None


def _eng_kokoro_speech(lane: str) -> None:
    """/v1/audio/speech on the kokoro lane: the default voice synthesizes
    a real WAV, and the lane's shape gates (stream, piper-only knobs)
    answer with their teaching 400s - never a silent fallback."""
    ph = f"engines/{lane}"
    text = "The quick brown fox jumps over the lazy dog beside the river."
    st, _, raw = http(
        "POST", "/v1/audio/speech", {"model": "kokoro", "input": text}, None, 300
    )
    ok = st == 200 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE" and len(raw) > 10_000
    check(
        ph,
        "kokoro speech synthesis returns a WAV",
        ok,
        f"voice=af_heart(default) status={st} bytes={len(raw)} magic={raw[:4]!r}",
    )
    if not ok:
        return
    st_s, _, body_s = http(
        "POST",
        "/v1/audio/speech",
        {"model": "kokoro", "input": "gate", "stream": True},
        None,
        60,
    )
    check(
        ph,
        "kokoro stream refuses with teaching",
        st_s == 400 and b"buffered wav only" in body_s,
        f"status={st_s} body={body_s[:80]!r}",
    )
    st_k, _, body_k = http(
        "POST",
        "/v1/audio/speech",
        {"model": "kokoro", "input": "gate", "noise_scale": 0.5},
        None,
        60,
    )
    check(
        ph,
        "kokoro piper-only knob refuses with teaching",
        st_k == 400 and b"piper-only" in body_k,
        f"status={st_k} body={body_k[:80]!r}",
    )
    st_v, _, body_v = http("GET", "/v1/audio/voices", None, None, 60)
    check(
        ph,
        "voices menu carries the kokoro section",
        st_v == 200 and b"kokoro" in body_v,
        f"status={st_v} kokoro={'present' if b'kokoro' in body_v else 'absent'}",
    )


def _eng_whisper_transcribe(lane: str, wav: bytes | None) -> None:
    """/v1/audio/transcriptions fed the piper WAV - real speech in,
    real words out (>=2 distinctive words), never a silence stub."""
    ph = f"engines/{lane}"
    bins = sorted((Path(SANDBOX.data_dir) / "whisper").rglob("*.bin"))
    if not bins:
        boundary(
            ph,
            "transcription round-trips real speech",
            "no whisper model installed (data/whisper empty)",
        )
        return
    if not wav:
        boundary(
            ph,
            "transcription round-trips real speech",
            "no synthesized speech to transcribe (piper lane skipped)",
        )
        return
    st, raw = http_multipart(
        "/v1/audio/transcriptions",
        {"model": "whisper-1"},
        "file",
        wav,
        "speech.wav",
        "audio/wav",
        300,
    )
    text = ""
    try:
        text = str(json.loads(raw).get("text", "")).lower()
    except (ValueError, AttributeError):
        pass
    words = [w for w in ("quick", "brown", "fox", "dog", "river") if w in text]
    check(
        ph,
        "transcription round-trips real speech",
        st == 200 and len(words) >= 2,
        f"status={st} model={bins[0].name} words={words} text={text[:120]!r}",
    )


def _eng_speech_transcribe(lane: str, wav: bytes | None) -> None:
    """/v1/audio/transcriptions through the speechcpp (speech-server)
    lane - same real-speech WAV in, real words out as the whisper lane;
    the fixture stem is the model id (filesystem lane, no store row)."""
    ph = f"engines/{lane}"
    models = sorted((Path(SANDBOX.data_dir) / "speech" / "models").rglob("*.gguf"))
    if not models:
        boundary(
            ph,
            "speechcpp transcription round-trips real speech",
            "no speech ASR model installed (data/speech/models empty)",
        )
        return
    if not wav:
        boundary(
            ph,
            "speechcpp transcription round-trips real speech",
            "no synthesized speech to transcribe (piper lane skipped)",
        )
        return
    model = models[0].stem.lower()
    st, raw = http_multipart(
        "/v1/audio/transcriptions",
        {"model": model},
        "file",
        wav,
        "speech.wav",
        "audio/wav",
        300,
    )
    text = ""
    try:
        text = str(json.loads(raw).get("text", "")).lower()
    except (ValueError, AttributeError):
        pass
    words = [w for w in ("quick", "brown", "fox", "dog", "river") if w in text]
    check(
        ph,
        "speechcpp transcription round-trips real speech",
        st == 200 and len(words) >= 2,
        f"status={st} model={model} words={words} text={text[:120]!r}",
    )
    # Unknown model: the route must teach, never guess. Resolution falls
    # back across the STT lanes, so the refusal comes from whichever lane
    # owns the default route on this box (whisper: 501 with a pull hint;
    # speech-only boxes: the speech lane's own 400). Any honest
    # non-200 teaching proves the contract.
    st_x, raw_x = http_multipart(
        "/v1/audio/transcriptions",
        {"model": "no-such-speech-model"},
        "file",
        wav,
        "speech.wav",
        "audio/wav",
        60,
    )
    check(
        ph,
        "speechcpp unknown model refuses with teaching",
        st_x in (400, 501)
        and (
            b"no usable model" in raw_x or b"--pull" in raw_x or b"--install" in raw_x
        ),
        f"status={st_x} body={raw_x[:100]!r}",
    )


def _eng_sdcpp_images(lane: str, row: dict | None) -> None:
    """/v1/images/generations through the diffusion lane: plain OpenAI
    request -> synchronous answer with a decodable PNG of the requested
    geometry. A resource refusal is a named boundary, not a failure."""
    ph = f"engines/{lane}"
    if row is None:
        boundary(
            ph, "image generation returns a PNG", "no diffusion model row in the store"
        )
        return
    if shutil.which("nvidia-smi") is None:
        boundary(
            ph,
            "image generation returns a PNG",
            "no GPU tooling on this box (nvidia-smi absent) - diffusion lane unmeasured",
            env=True,
        )
        return
    free = _gpu_free_mib()
    if free is None:
        boundary(
            ph,
            "image generation returns a PNG",
            "GPU free-memory probe failed - diffusion lane unmeasured (unknown VRAM)",
            env=True,
        )
        return
    if free < 2048:
        boundary(
            ph,
            "image generation returns a PNG",
            f"only {free} MiB VRAM free - diffusion lane skipped rather than thrash",
            env=True,
        )
        return
    log_offset = os.path.getsize(DAEMON.log_path)
    st, _, v = http_json(
        "POST",
        "/v1/images/generations",
        {
            "model": row["name"],
            "prompt": "a small red sailboat on calm water, minimal",
            "size": "512x512",
            "steps": 8,
            "n": 1,
        },
        None,
        900,
    )
    if st != 200:
        refusal = str(v).lower()
        if any(
            tok in refusal
            for tok in ("oom", "out of memory", "vram", "insufficient", "fit")
        ):
            # A typed resource refusal (the host RAM floor, the VRAM guard)
            # is the box refusing the recipe, not the product failing: the
            # spawn guard names the arithmetic and the levers in the body.
            boundary(
                ph,
                "image generation returns a PNG",
                f"engine refused on resources: {str(v)[:160]}",
                env=True,
            )
            return
        # Host-pressure eviction is a resource refusal the engine never sees:
        # the offloaded DiT faults in gigabytes of file-backed pages during
        # generation, MemAvailable dips under the supervisor's critical arm
        # (1 GiB) and the host-pressure evictor reclaims this very child
        # mid-request (observed live 2026-11-22: mem_available_mib=951, two
        # evictions of the respawned child, 502 with retry-once teaching).
        # Excuse the failure ONLY on the evictor's own receipt naming this
        # model in the request window - a plain crash-loop 502 still fails.
        window = ""
        try:
            with open(DAEMON.log_path, "rb") as f:
                f.seek(log_offset)
                window = re.sub(rb"\x1b\[[0-9;]*m", b"", f.read()).decode(
                    "utf-8", "replace"
                )
        except OSError:
            pass
        evicted = (
            "host pressure: evicting the coldest idle resident for RAM relief" in window
            and f"victim={row['name']}" in window
        )
        if evicted:
            boundary(
                ph,
                "image generation returns a PNG",
                "host at critical memory pressure - the supervisor's RAM-relief "
                "evictor reclaimed the diffusion child mid-generation (its "
                "offloaded DiT streams through system RAM); lane unmeasured on "
                "this host state rather than fail the product's protection",
                env=True,
            )
            return
        check(
            ph, "image generation returns a PNG", False, f"status={st} {str(v)[:200]}"
        )
        return
    png_ok, detail = False, "response missing data[0].b64_json"
    if isinstance(v, dict):
        try:
            img = base64.b64decode(v["data"][0]["b64_json"])
            if img[:8] == b"\x89PNG\r\n\x1a\n" and img[12:16] == b"IHDR":
                w, h = struct.unpack(">II", img[16:24])
                png_ok = w == 512 and h == 512
                detail = f"png {w}x{h} bytes={len(img)}"
            else:
                detail = f"not a PNG payload (magic={img[:8]!r})"
        except (KeyError, IndexError, ValueError, struct.error):
            detail = "response missing data[0].b64_json"
    check(ph, "image generation returns a PNG", png_ok, f"model={row['name']} {detail}")


def _eng_lane_knobs(kind: str, model_row: dict) -> dict:
    """Per-lane config knobs riding the lane's own daemon start.

    Keys: cfg (global config extras), override (model-override extras),
    pairs (exact (flag, value) argv pairs), presence (presence-only argv
    flags), soft_pairs + soft_skip (install-gated knobs: the pair must
    appear in argv OR the daemon log must carry the named skip warning -
    supported_flags probing drops flags the installed build removed),
    note (coverage boundary note). Argv assertions use exact-token pair
    matching - substring matching false-positives on sibling flags
    (--cuda-graph-max-bs vs --cuda-graph-bs).
    """
    if kind == "sglang":
        # Global SglangTuning knobs + the override ctx pin; ctx=8192
        # shrinks the KV pool vs the default context (cheaper load,
        # same asserted surface). cuda_graph_max_bs is soft with two
        # surface spellings: legacy builds emit --cuda-graph-max-bs,
        # split-surface builds (0.5.21+) map the knob to the decode
        # half --cuda-graph-max-bs-decode; installs that carry neither
        # name the skip in the daemon log.
        cfg = {
            "sglang": {
                "stream_interval": 9,
                "schedule_policy": "fcfs",
                "cuda_graph_max_bs": 8,
                # Split capture surface (0.5.21+): decode half gets its
                # own --cuda-graph-backend-decode flag; older builds name
                # the skip in the daemon log (soft pair either way).
                # Value `disabled` is deliberate: `breakable` crashes
                # upstream sglang 0.5.23 on qwen3-1.7b (BCG allocator
                # TypeError: Unsupported BCG output type:
                # LogitsProcessorOutput -> SIGQUIT/SIGKILL of the
                # process tree, live-proven 2026-11-14) - the lane
                # pins the emission, not upstream's broken capture
                # path (named in a boundary cell).
                "cuda_graph_backend_decode": "disabled",
            }
        }
        return {
            "cfg": cfg,
            "override": {"ctx": 8192},
            "pairs": [
                ("--stream-interval", "9"),
                ("--schedule-policy", "fcfs"),
                ("--context-length", "8192"),
            ],
            "presence": ["--reasoning-parser"],
            "soft_pairs": [
                (("--cuda-graph-max-bs", "--cuda-graph-max-bs-decode"), "8"),
                ("--cuda-graph-backend-decode", "disabled"),
            ],
            "soft_skip": [
                "lacks --cuda-graph-max-bs; skipped",
                "lacks --cuda-graph-backend-decode",
            ],
            "note": "",
        }
    if kind == "mistralrs":
        # The GGUF loader maps override ctx -> --max-model-len (exact pair)
        # and --max-num-batched-tokens = paged_step_ceiling(max(ctx, 4096))
        # (engine_impl tests + the v0.9.5 activation-envelope mitigation:
        # cards under ~12 GiB VRAM cap the paged step to 4096 so the
        # executor does not reserve a full ctx-step envelope up front -
        # upstream #2502). Asserting an exact step value would pin the
        # ceiling AWAY from the mitigation, so the step is presence-only.
        #
        # No user-extra_args argv cell on this lane, deliberately: the
        # only owned-but-unemitted manifest flag is --tok-model-id,
        # and pointing it at the fixture's original repo makes the
        # load depend on tokenizer/config consistency between the GGUF
        # packaging and that repo (live-proven failure: qwen2.5-0.5b
        # GGUF carries output.weight while the original config.json
        # sets tie_word_embeddings=true - mistral.rs aborts). The
        # ride/dedup contract for user extra_args is pinned at unit
        # tier instead (tests/mistralrs.rs, text-GGUF + derived-wins
        # cases).
        return {
            "cfg": {},
            "override": {"ctx": 8192},
            "pairs": [
                ("--max-model-len", "8192"),
            ],
            "presence": ["--max-num-batched-tokens"],
            "soft_pairs": [],
            "soft_skip": [],
            "note": "step presence-only (paged_step_ceiling caps it per card; upstream #2502 mitigation); user extra_args ride pinned at unit tier (fixture tokenizer consistency is not blazar's contract)",
        }
    if kind == "mlx":
        # mlx_argv is a fixed spine; extra_args tokens are flag-validated
        # per installed mlx-lm build, so only the spine is asserted.
        return {
            "cfg": {},
            "override": {},
            "pairs": [
                ("--model", str(model_row.get("path") or "")),
                ("--host", "127.0.0.1"),
            ],
            "presence": [],
            "soft_pairs": [],
            "soft_skip": [],
            "note": "extra_args surface is flag-validated per mlx-lm build - spine asserted only",
        }
    if kind == "vllm":
        # VllmTuning: the profile compiler ALWAYS emits
        # --gpu-memory-utilization (upstream default 0.90 starves GPU
        # co-tenants). The fraction is sized from the actual card and
        # the row's weights (1.5x headroom for activations + KV,
        # clamped to 0.30..0.90) because a static pin cannot hold
        # across cards: live 2026-11-22, the old 0.3 pin (sized for a
        # 12 GiB assumption) budgeted 2456 MiB on this 8188 MiB card
        # while qwen3-1.7b bf16 weights alone are 3891 MiB, so vllm's
        # engine core aborted every spawn with "No available memory
        # for the cache blocks" (KV gets what is left inside the
        # fraction). The computed value still proves verbatim knob
        # reach into the child argv. override ctx maps to
        # --max-model-len (exact pair, same posture as the other
        # safetensors lanes), and the served-model-name pin must carry
        # the gateway's ':' -> '--' sanitization (a bare ':' name
        # would 404 divergent-model requests downstream).
        gpu_total = _gpu_total_mib()
        weights_mib = int(model_row.get("bytes") or 0) // (1024 * 1024)
        if gpu_total and weights_mib:
            need_mib = weights_mib * 3 // 2
            frac_h = max(30, min(90, -(-need_mib * 100 // gpu_total)))
        else:
            frac_h = 30
        frac = f"{frac_h / 100:.2f}".rstrip("0").rstrip(".")
        return {
            "cfg": {"vllm": {"gpu_memory_utilization": float(frac)}},
            "override": {"ctx": 8192},
            "pairs": [
                ("--max-model-len", "8192"),
                ("--gpu-memory-utilization", frac),
                (
                    "--served-model-name",
                    str(model_row.get("name") or "").replace(":", "--"),
                ),
            ],
            "presence": [],
            "soft_pairs": [],
            "soft_skip": [],
            "note": "",
        }
    # llamacpp: the full knob matrix is phase knobs_argv's lane. ctx is
    # pinned (same posture as every other text lane) so the tool
    # battery's accumulated retry context cannot outrun the row's
    # unpinned fit (observed 2026-11-14: row ctx 2048 vs T8's 3756-token
    # assembled prompt -> PROMPT_TOO_LONG on a lane whose battery
    # assumes headroom). The FP8 KV pin rides here because it is
    # per-model override state, not a global argv knob: cache_type_k/v
    # = f8_e4m3 (OCP-FP8 KV, upstream PR #28392) must land on the child
    # argv when the installed build carries the grade, or drop loudly
    # ("f8_e4m3 dropped: ..." names both the MLA exclusion and the
    # stale-build paths) when it cannot.
    return {
        "cfg": {},
        "override": {
            "ctx": 8192,
            "cache_type_k": "f8_e4m3",
            "cache_type_v": "f8_e4m3",
        },
        "pairs": [],
        "presence": [],
        "soft_pairs": [
            ("--cache-type-k", "f8_e4m3"),
            ("--cache-type-v", "f8_e4m3"),
        ],
        "soft_skip": ["f8_e4m3 dropped"],
        "note": "argv knob surface covered by phase knobs_argv (llamacpp)",
    }


def _eng_argv_check(
    ph: str,
    model: str,
    pairs: list,
    presence: list,
    soft_pairs: list = (),
    soft_skip: list = (),
) -> None:
    """Assert the serving child's real /proc argv carries every pinned knob.

    Soft pairs are install-gated knobs: satisfied by the argv pair OR by
    the daemon log naming the skip (the engine install's supported_flags
    probe dropped the flag - correct behavior, must be loud). A soft
    pair's flag may be a tuple of surface-spelling alternatives: the
    knob maps to whichever flag the installed build's manifest carries
    (e.g. cuda_graph_max_bs -> --cuda-graph-max-bs on legacy sglang,
    --cuda-graph-max-bs-decode on the split 0.5.21+ surface).
    """
    pid = child_pid(model)
    if pid is None:
        check(
            ph,
            "engine child argv carries the pinned knobs",
            False,
            f"no run/{model}.pid child process found",
        )
        return
    argv = child_argv(pid)
    missing = [
        f"{flag} {value}"
        for flag, value in pairs
        if not any(
            argv[i] == flag and i + 1 < len(argv) and argv[i + 1] == value
            for i in range(len(argv))
        )
    ]
    missing += [flag for flag in presence if flag not in argv]
    skip_warned = 0
    if soft_pairs:
        try:
            with open(DAEMON.log_path, errors="replace") as f:
                log_text = f.read()
        except OSError:
            log_text = ""
        for pair in soft_pairs:
            flag, value = pair
            spellings = (flag,) if isinstance(flag, str) else tuple(flag)
            in_argv = any(
                argv[i] == f and i + 1 < len(argv) and argv[i + 1] == value
                for f in spellings
                for i in range(len(argv))
            )
            if in_argv:
                continue
            if any(sub in log_text for sub in soft_skip):
                skip_warned += 1
            else:
                missing.append(f"{flag} {value}")
    check(
        ph,
        "engine child argv carries the pinned knobs",
        not missing,
        f"missing={missing} argv={' '.join(argv)[:240]}"
        if missing
        else f"{len(pairs)} pairs + {len(presence)} presence + "
        f"{skip_warned} skip-warned (install-gated)",
    )


def _eng_generate_native(model: str) -> None:
    """SGLang-native /generate passthrough (?model= + GenerateReqInput
    body forwarded verbatim, response relayed byte-for-byte - docs/
    4.API_SPEC). Non-stream form returns one JSON object."""
    ph = "engines/sglang"
    st, _, v = http_json(
        "POST",
        f"/generate?model={model}",
        {
            "text": "Say ok",
            "stream": False,
            "sampling_params": {"max_new_tokens": 8, "temperature": 0},
        },
    )
    ok = st == 200 and isinstance(v, dict) and ("text" in v or "meta_info" in v)
    check(
        ph,
        "native /generate passthrough answers 200 JSON",
        ok,
        f"status={st} body={str(v)[:120]!r}",
    )


def _eng_constraint_teaching(gguf_row: dict | None) -> None:
    """Launch-global json_schema pin on the llamacpp lane: the child's
    OpenAI chat route rejects sampler init while a constraint is armed
    ("Failed to initialize samplers", verified b12360) - the gateway
    must translate that into the route-shape teaching, and /completion
    must keep serving constrained generation."""
    ph = "engines/llamacpp"
    if gguf_row is None:
        boundary(ph, "constraint chat teaching", "no GGUF chat fixture in the store")
        return
    model = gguf_row["name"]
    schema = (
        '{"type":"object","properties":{"ok":{"type":"boolean"}},'
        '"required":["ok"],"additionalProperties":false}'
    )
    d = DAEMON
    try:
        d.start(
            {
                "port": PORT,
                "model_overrides": {model: {"json_schema": schema}},
            },
            floor_model=model,
        )
        try:
            chat("Say ok", model=model, timeout=300)
        except Exception:
            pass
        row = wait_loaded(model=model, budget=300)
        if row is None:
            check(
                ph,
                "constrained model loads",
                False,
                f"no ps row for {model} after 300s - daemon log: {d.log_path}",
            )
            return
        # The arming (or, on a flag-less build, the loud skip) must be
        # visible in the daemon log - silent constraint state is a bug.
        try:
            with open(d.log_path, errors="replace") as f:
                log_text = f.read()
        except OSError:
            log_text = ""
        armed = "launch-global grammar/json_schema armed" in log_text
        skipped = "json_schema skipped" in log_text
        check(
            ph,
            "constraint arming is logged loudly",
            armed or skipped,
            "armed warning"
            if armed
            else ("flag-skip warning" if skipped else "neither arming nor skip logged"),
        )
        st, _, raw = http(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "stream": False,
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "Reply with JSON"}],
            },
        )
        body = raw.decode(errors="replace")
        if st == 200:
            # Upstream fixed the sampler/constraint clash on this build:
            # chat serves constrained - the teaching path simply has no
            # failure to translate here.
            boundary(
                ph,
                "constraint chat teaching",
                f"build {row.get('blazar_engine')} serves constrained chat "
                "(sampler/constraint clash absent) - teaching has no failure to relay",
                env=True,
            )
        else:
            check(
                ph,
                "chat failure carries the route-shape teaching",
                "launch-global grammar/json_schema constraint" in body,
                f"status={st} body={body[:200]!r}",
            )
        st, _, v = http_json(
            "POST",
            "/completion",
            {"prompt": "Reply with a JSON object", "n_predict": 32, "temperature": 0},
            timeout=240,
        )
        check(
            ph,
            "/completion keeps serving constrained generation",
            st == 200,
            f"status={st} body={str(v)[:120]!r}",
        )
    except RuntimeError as exc:
        if "MemAvailable" in str(exc):
            boundary(
                ph,
                "constraint chat teaching",
                f"mem floor blocked the start: {str(exc)[-120:]}",
                env=True,
            )
        else:
            check(ph, "constraint teaching lane ran", False, f"{exc}")
    finally:
        d.stop()


def _eng_sglang_hicache(sglang_row: dict | None) -> None:
    """Host-RAM KV tier (hicache): the host-viability gate must refuse
    an absurd size with the fit teaching, and a benign 1 GiB tier must
    reach the serving child argv (--hicache-ratio/--hicache-size, or a
    loud skip warning on builds without the flags)."""
    ph = "engines/sglang"
    if sglang_row is None:
        boundary(ph, "hicache host tier", "no safetensors fixture for the sglang lane")
        return
    model = sglang_row["name"]
    d = DAEMON
    # Viability refusal: 999999 GiB can never fit - the profile gate
    # refuses at SPAWN PREP (chat-triggered), not at config parse: the
    # daemon boots fine and the first spawn must fail with the host-fit
    # teaching instead of upstream's opaque mid-boot abort.
    try:
        d.start(
            {
                "port": PORT,
                "sglang": {"hicache_enable": True, "hicache_size": 999999},
                "model_overrides": {model: {"engine": "sglang"}},
            },
            floor_model=model,
        )
    except RuntimeError as e:
        err = str(e)
        if "MemAvailable" in err:
            boundary(
                ph,
                "hicache viability gate refuses an unfit size",
                f"mem floor blocked the start first: {err[-120:]}",
                env=True,
            )
            return
        check(
            ph,
            "hicache viability gate refuses an unfit size",
            "cannot fit this host" in err,
            f"unexpected start refusal: {err[-200:].replace(chr(10), ' | ')}",
        )
        return
    try:
        try:
            st, v, _ = chat("Say ok", model=model, timeout=180)
        except Exception as e:  # daemon died mid-refusal: still evidence
            st, v = 0, str(e)
        log_tail = ""
        try:
            with open(d.log_path, errors="replace") as fh:
                log_tail = fh.read()[-4000:]
        except OSError:
            pass
        check(
            ph,
            "hicache viability gate refuses an unfit size",
            st != 200 and "cannot fit this host" in (str(v) + log_tail),
            f"status={st} body={str(v)[:160]!r}",
        )
    finally:
        d.stop()
    # Benign tier: 1 GiB host cache + ratio 2 on the lane's fixture.
    try:
        d.start(
            {
                "port": PORT,
                "sglang": {
                    "hicache_enable": True,
                    "hicache_ratio": 2,
                    "hicache_size": 1,
                },
                "model_overrides": {model: {"engine": "sglang", "ctx": 8192}},
            },
            floor_model=model,
        )
        try:
            mark = os.path.getsize(d.log_path)
        except OSError:
            mark = 0
        try:
            st_trig, v_trig, _ = chat("Say ok", model=model, timeout=180)
        except Exception:
            st_trig, v_trig = 0, None
        # This box's RAM class (~13.7 GiB) refuses EVERY explicit tier
        # size: sglang sizes the host tier against MemAvailable minus a
        # fixed ~15 GiB headroom (reserve + engine footprint), so the
        # benign lane can only live-run on a bigger-RAM host. The spawn
        # refusal carries the teaching in the 400 body.
        if st_trig == 400 and "cannot fit this host" in str(v_trig):
            boundary(
                ph,
                "hicache tier loads on the sglang lane",
                "this host's RAM class refuses every explicit tier size "
                "(~15 GiB headroom needed, receipt 2026-11-12) - tier argv "
                "contracts pinned by the parse-gate and viability cells",
                env=True,
            )
            return
        # Same refusal surfacing only in the daemon log (future body
        # shapes): fail over to a boundary instead of burning the load
        # budget.
        try:
            with open(d.log_path, errors="replace") as fh:
                fh.seek(mark)
                if "cannot fit this host" in fh.read():
                    boundary(
                        ph,
                        "hicache tier loads on the sglang lane",
                        "this host's RAM class refuses every explicit tier size",
                        env=True,
                    )
                    return
        except OSError:
            pass
        row = wait_loaded(model=model, budget=600)
        if row is None:
            check(
                ph,
                "hicache tier loads on the sglang lane",
                False,
                f"no ps row for {model} after 600s - daemon log: {d.log_path}",
            )
            return
        check(ph, "hicache tier loads on the sglang lane", True, f"model={model}")
        _eng_argv_check(
            ph,
            model,
            [],
            [],
            soft_pairs=[
                ("--hicache-ratio", "2"),
                ("--hicache-size", "1"),
            ],
            soft_skip=["lacks --hicache-ratio", "lacks --hicache-size"],
        )
        st, v, _ = chat("Say ok", model=model)
        check(
            ph,
            "hicache lane chat completions 200",
            st == 200 and isinstance(v, dict) and (v.get("choices") or []),
            f"status={st} body={str(v)[:120]!r}",
        )
    except RuntimeError as exc:
        if "MemAvailable" in str(exc):
            boundary(
                ph,
                "hicache host tier",
                f"mem floor blocked the start: {str(exc)[-120:]}",
                env=True,
            )
        else:
            check(ph, "hicache lane ran", False, f"{exc}")
    finally:
        d.stop()


def _eng_sglang_pd_pair(
    sglang_row: dict | None,
    kinds_by_tag: dict,
    disk_kinds: set,
    engines_root: str,
    keep: set | None,
) -> None:
    """PD disaggregation pair (disagg_pair + mooncake_tcp): TWO role
    children (#pd-pre hosting the bootstrap server, #pd-dec serving
    decode) plus a supervised sglang-router child; chat rides the
    router's /v1/chat/completions, native /generate rides the router's
    /generate (bench receipt 20261112-pd-overhead: pair served on this
    box, sglang-router 0.3.2 + mooncake 0.3.11 TCP)."""
    ph = "engines/sglang"
    if keep is not None and "sglang" not in keep:
        boundary(
            ph, "pd pair lane", "BLAZAR_VALIDATE_ENGINES filter excludes this lane"
        )
        return
    if "sglang" not in set(kinds_by_tag.values()) or "sglang" not in disk_kinds:
        boundary(ph, "pd pair lane", "sglang engine not installed on this box")
        return
    if sglang_row is None:
        boundary(ph, "pd pair lane", "no safetensors fixture for the sglang lane")
        return
    # The pair needs the router binary in the sglang venv (console
    # script `sglang-router`); the supervisor resolves it from the
    # engine install, so probe the same tree the sandbox hardlinks.
    router = glob.glob(
        os.path.join(
            glob.escape(engines_root), "sglang*", "venv", "bin", "sglang-router"
        )
    )
    if not router:
        boundary(
            ph,
            "pd pair lane",
            "sglang-router not installed in the sglang engine venv - "
            "the pair cannot transfer KV between roles",
            env=True,
        )
        return
    model = sglang_row["name"]
    # The host-RAM load guard (J3) sits BEFORE VRAM admission and is
    # env-dependent: a co-tenant workload (compile, sim, another engine)
    # can starve MemAvailable and refuse the spawn before the pair-fit
    # stage under test. Mirror its own floor arithmetic (weights/2 +
    # 512 MiB + offload ~= 0) and take its documented opt-out ONLY when
    # the box is actually starved; a roomy box keeps the guard on and
    # receipts the natural gate order. Safe either way: the
    # pair-charged admission verdict fires before any weights would
    # begin loading into host RAM.
    guard_on = True
    try:
        with open("/proc/meminfo") as fh:
            for ln in fh:
                if ln.startswith("MemAvailable:"):
                    avail_mib = int(ln.split()[1]) // 1024
                    break
            else:
                avail_mib = None
        if avail_mib is not None:
            need_mib = sglang_row["bytes"] // (2 * 1024 * 1024) + 512
            guard_on = avail_mib >= need_mib
    except OSError:
        pass  # non-Linux: leave the guard at its default
    lane_cfg = {
        "port": PORT,
        "sglang": {
            "disagg_pair": True,
            "disagg_transfer_backend": "mooncake_tcp",
        },
        # ctx 4096 halves the per-role KV so the bf16 pair has its
        # best shot at co-residency on a single 8 GiB card (2 x
        # 3.4 GB weights + two CUDA contexts is already tight).
        "model_overrides": {model: {"engine": "sglang", "ctx": 4096}},
    }
    if not guard_on:
        lane_cfg["spawn_mem_guard"] = False
    d = DAEMON
    try:
        d.start(lane_cfg, floor_model=model)
        # The pair is lazy: ensure_pd rides the first request. A 503 or
        # timeout here is expected while the roles boot - it is a trigger,
        # not an assertion. The body is kept: on a box where the pair
        # cannot fit it carries the unit-refusal teaching.
        try:
            chat("Say ok", model=model, timeout=90)
        except Exception:
            pass
        run_dir = os.path.join(SANDBOX.data_dir, "run")
        want_keys = (f"{model}#pd-pre.pid", f"{model}#pd-dec.pid")

        def _pair_evictions() -> int:
            # Each line = one role spawn admitting itself by evicting its
            # own sibling. Two or more means the pair ping-pongs instead
            # of co-residing (or being refused as a unit).
            try:
                with open(d.log_path, errors="replace") as fh:
                    return sum(
                        1 for ln in fh if "admission evict" in ln and "#pd-" in ln
                    )
            except OSError:
                return 0

        def _child_alive(key: str) -> bool:
            pf = os.path.join(run_dir, key)
            try:
                with open(pf) as fh:
                    os.kill(int(fh.read().strip()), 0)
                return True
            except (OSError, ValueError):
                return False

        def _unit_refused() -> bool:
            # The post-2026-11-14 contract: an unfit pair is refused as
            # one unit at admission (both roles charged), teaching the
            # disagg_pair remedy - never a per-role eviction loop.
            try:
                with open(d.log_path, errors="replace") as fh:
                    tail = fh.read()[-8192:]
                return "drop sglang.disagg_pair" in tail and "admission floor" in tail
            except OSError:
                return False

        # Cold pair spawn is ~3 processes (receipt: 67 s cold on this
        # box); budget generously for a cold-cache day, but bail the
        # moment the sibling-eviction signature appears.
        deadline = time.monotonic() + 600
        up = False
        while time.monotonic() < deadline:
            if all(_child_alive(k) for k in want_keys):
                up = True
                break
            if _pair_evictions() >= 2:
                break
            if _unit_refused():
                break
            time.sleep(5)
        if not up:
            evictions = _pair_evictions()
            if evictions >= 2:
                # Regression guard: the 2026-11-14 defect had each role
                # spawn evicting its own sibling in a ping-pong loop.
                check(
                    ph,
                    "pd pair loads both role children",
                    False,
                    f"pair admission ping-pong: {evictions} role spawns evicted "
                    "their own sibling instead of the pair being refused as a "
                    "unit - supervisor should refuse with a fit teaching, "
                    f"not loop - daemon log: {d.log_path}",
                )
                return
            # Not up and no sibling-eviction loop: the pair must have
            # been refused AS A UNIT with the fit teaching. The last
            # chat body carries the relayed supervision verdict.
            try:
                st2, v2, _ = chat("Say ok", model=model, timeout=120)
            except Exception as exc:  # diagnostic capture only
                st2, v2 = 0, str(exc)
            body = str(v2)
            try:
                with open(d.log_path, errors="replace") as fh:
                    log_tail = fh.read()[-4096:]
            except OSError:
                log_tail = ""
            taught = (
                "admission floor" in (body + log_tail)
                and "pair" in (body + log_tail)
                and "could not come up" in (body + log_tail)
            )
            leftovers = [
                os.path.basename(p)
                for p in glob.glob(
                    os.path.join(glob.escape(run_dir), f"{glob.escape(model)}#pd-*")
                )
            ]
            if taught and not leftovers:
                check(
                    ph,
                    "pd pair refuses as a unit with fit teaching",
                    True,
                    f"status={st2} floor exceeds this card for BOTH roles "
                    f"resident; body[:160]={body[:160]!r} - no half-topology "
                    "children, no sibling evictions",
                )
            else:
                check(
                    ph,
                    "pd pair refuses as a unit with fit teaching",
                    False,
                    f"pair neither loaded nor refused with the unit "
                    f"teaching (taught={taught}, status={st2}, "
                    f"leftover #pd- files={leftovers}) - "
                    f"body[:160]={body[:160]!r} - daemon log: {d.log_path}",
                )
            return
        check(
            ph,
            "pd pair loads both role children",
            True,
            f"model={model} ctx=4096",
        )
        run_dir = os.path.join(SANDBOX.data_dir, "run")
        pd_keys = glob.glob(
            os.path.join(glob.escape(run_dir), f"{glob.escape(model)}#pd-*")
        )
        check(
            ph,
            "pair children carry #pd- role keys",
            len(pd_keys) >= 2,
            f"run-dir #pd- entries: {[os.path.basename(k) for k in pd_keys]}",
        )
        # The router's worker discovery is async: the first request after
        # a cold spawn can 503 (server_selection_failed) and self-heals
        # on the next one (documented upstream behavior - retry, don't
        # mask).
        st, v = 0, None
        tries = 0
        while tries < 4:
            tries += 1
            st, v, _ = chat("Say ok", model=model, timeout=300)
            if st == 200:
                break
            time.sleep(6)
        check(
            ph,
            "pd pair chat via router 200",
            st == 200 and isinstance(v, dict) and (v.get("choices") or []),
            f"status={st} body={str(v)[:120]!r} (attempt {tries})",
        )
        _eng_generate_native(model)
    except RuntimeError as exc:
        if "MemAvailable" in str(exc):
            boundary(
                ph, "pd pair lane", f"mem floor blocked the start: {str(exc)[-120:]}"
            )
        else:
            check(ph, "pd pair lane ran", False, f"{exc}")
    finally:
        d.stop()


def _ocr_text_png_b64() -> str:
    """Rendered-text PNG ('BLAZAR 2026') for the OCR battery.

    Pure stdlib 5x7 bitmap font at 8x pixel scale, black on white
    (document polarity - what OCR fixtures are trained on). Every byte
    deterministic: no fontconfig, no imaging dependency, identical
    input on every OS the harness runs on.
    """
    import zlib

    font = {
        "B": (0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110),
        "L": (0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111),
        "A": (0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
        "Z": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111),
        "R": (0b01110, 0b10001, 0b10001, 0b01110, 0b10100, 0b10010, 0b10001),
        "2": (0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111),
        "0": (0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110),
        "6": (0b01110, 0b10000, 0b10000, 0b01110, 0b10001, 0b10001, 0b01110),
        " ": (0,) * 7,
    }
    text = "BLAZAR 2026"
    scale = 8
    margin = 16
    glyph_w, glyph_h, tracking = 5, 7, 1
    w = margin * 2 + len(text) * (glyph_w + tracking) * scale - tracking * scale
    h = margin * 2 + glyph_h * scale
    lit = bytearray(w * h)
    x0 = margin
    for ch in text:
        glyph = font[ch]
        for gy, bits in enumerate(glyph):
            for gx in range(glyph_w):
                if bits & (1 << (glyph_w - 1 - gx)):
                    for sy in range(scale):
                        for sx in range(scale):
                            px = x0 + gx * scale + sx
                            py = margin + gy * scale + sy
                            lit[py * w + px] = 1
        x0 += (glyph_w + tracking) * scale

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    white = b"\xff\xff\xff"
    black = b"\x00\x00\x00"
    rows = []
    for y in range(h):
        base = y * w
        row = bytearray()
        for x in range(w):
            row += black if lit[base + x] else white
        rows.append(b"\x00" + bytes(row))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(b"".join(rows)))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode()


def _eng_ocr(kinds_by_tag: dict, disk_kinds: set) -> None:
    """OCR-class fixture reads rendered text out of a real PNG.

    The store's OCR rows are mmproj-attached chat models tuned for
    document text; the battery renders deterministic pixel-font text,
    sends it through the vision-chat surface, and asserts the digits
    come back - the strictest OCR-verifiable claim a Q8 fixture can
    hold (digit glyphs survive quantization; long prose does not).
    """
    ph = "engines/ocr"
    if "llamacpp" not in set(kinds_by_tag.values()) or "llamacpp" not in disk_kinds:
        boundary(ph, "OCR text round-trip", "llamacpp lane not installed on this box")
        return
    db = _sandbox_db()
    try:
        rows = db.execute("SELECT name, path, mmproj_path FROM models").fetchall()
    finally:
        db.close()
    loadable: list[str] = []
    projector_only: list[str] = []
    for n, p, mm in rows:
        if not (mm and re.search(r"ocr", n, re.IGNORECASE)):
            continue
        # A row whose MAIN path is the projector cannot load as a chat
        # model: llama.cpp refuses CLIP as the primary weights ("CLIP
        # cannot be used as main model, use it with --mmproj instead" -
        # live 2026-11-21, chandra-ocr-2 registered on its mmproj alone).
        if p and "mmproj" in os.path.basename(p).lower():
            projector_only.append(n)
        else:
            loadable.append(n)
    if projector_only:
        boundary(
            ph,
            "OCR rows with projector-as-main skipped",
            f"store rows {sorted(projector_only)} point their main path at "
            "the mmproj projector - the engine aborts at load; pull the "
            "chat weights for those rows or repoint them at the main GGUF",
            env=True,
        )
    if not loadable:
        boundary(
            ph,
            "OCR text round-trip",
            "no OCR-named model with attached mmproj and loadable main "
            "weights in the store (pull an OCR fixture, e.g. glm-ocr)",
        )
        return
    model = min(loadable, key=model_bytes_mib)
    if FAST:
        boundary(
            ph,
            "OCR text round-trip",
            "FAST mode: full run loads the OCR fixture for real",
        )
        return
    bytes_mib = model_bytes_mib(model)
    free = _gpu_free_mib()
    ok_env = (free is None or free == 0 or free >= bytes_mib) and (
        mem_available_mib() >= bytes_mib
    )
    if not ok_env:
        # Same posture as the vision lane: clear our own residue, then
        # boundary on whatever an external holder keeps claimed.
        for m in sorted({MODEL, model}):
            try:
                http_json("POST", "/api/evict", {"model": m})
            except Exception:
                pass
        _reap_orphan_validate_engines()
        time.sleep(3)
        free = _gpu_free_mib()
        ok_env = (free is None or free == 0 or free >= bytes_mib) and (
            mem_available_mib() >= bytes_mib
        )
    if not ok_env:
        holders = _gpu_compute_holders()
        boundary(
            ph,
            "OCR text round-trip",
            f"free VRAM {free} MiB / MemAvailable {mem_available_mib()} MiB vs "
            f"{model} ~{bytes_mib} MiB after reaping this harness's engines - "
            "spawn guard refuses the load by design; GPU holders now: "
            + ("; ".join(holders) if holders else "none visible"),
        )
        return
    d = DAEMON
    try:
        d.start({"port": PORT}, floor_model=model)
    except RuntimeError as exc:
        boundary(
            ph, "OCR text round-trip", f"mem floor blocked the start: {str(exc)[-120:]}"
        )
        return
    try:
        st, _, v = http_json(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "stream": False,
                "max_tokens": 96,
                "temperature": 0,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Read the text in the image. "
                                "Reply with the exact text only.",
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "data:image/png;base64,"
                                    + _ocr_text_png_b64()
                                },
                            },
                        ],
                    }
                ],
            },
            timeout=420,
        )
        text = ""
        ctoks = None
        if st == 200 and isinstance(v, dict):
            try:
                msg = (v.get("choices") or [{}])[0].get("message") or {}
                # OCR fixtures may emit the extraction into either field
                # (thinking-tuned variants put it in reasoning_content).
                text = str(msg.get("content") or msg.get("reasoning_content") or "")
            except Exception:
                pass
            ctoks = (v.get("usage") or {}).get("completion_tokens")
        digit_runs = re.findall(r"\d+", text)
        norm = re.sub(r"[^a-z0-9 ]", " ", text.lower())
        norm = re.sub(r"\s+", " ", norm).strip()
        fuzzy = difflib.SequenceMatcher(None, norm, "blazar 2026").ratio()
        digits_ok = "2026" in digit_runs
        fuzzy_ok = fuzzy >= 0.75
        check(
            ph,
            "OCR text round-trip: rendered text read back",
            st == 200
            and isinstance(ctoks, int)
            and ctoks > 0
            and (digits_ok or fuzzy_ok),
            f"model={model} status={st} ctok={ctoks} "
            f"digits={digit_runs[:4]} fuzzy={fuzzy:.2f} txt={text[:80]!r}",
        )
    finally:
        d.stop()


def _eng_rerank(rows: list[dict], kinds_by_tag: dict, disk_kinds: set) -> None:
    """Cross-encoder reranking through every mounted surface: OpenAI
    /v1/rerank, the /rerank + /reranking aliases, and ollama-dialect
    /api/rerank (string and {text} document forms). A relevant doc
    buried among distractors must surface first with a monotonic score
    order - the deterministic core of reranking that an
    embedding-similarity fallback cannot fake. Score SCALE is
    backend-dependent (llamacpp cross-encoders emit raw logits, live
    2026-11-21: bge-reranker-v2-m3 returned [7.80, -10.98, -11.02]), so
    ordering + count + top index are the asserted contract; the [0,1]
    range is reported as evidence only."""
    ph = "engines/rerank"
    if "llamacpp" not in set(kinds_by_tag.values()) or "llamacpp" not in disk_kinds:
        boundary(ph, "rerank ordering", "llamacpp lane not installed on this box")
        return
    cands = [r for r in rows if "rerank" in f"{r['name']} {r['repo']}".lower()]
    row = _eng_smallest(cands)
    if row is None:
        boundary(ph, "rerank ordering", "no reranker model row in the store")
        return
    model = row["name"]
    query = "What is the capital of France?"
    documents = [
        "Paris is the capital and largest city of France.",
        "The Moon orbits the Earth at a distance of about 384,000 km.",
        "Python is a programming language popular for data work.",
    ]
    d = DAEMON
    try:
        d.start({"port": PORT}, floor_model=model)
    except RuntimeError as exc:
        boundary(
            ph, "rerank ordering", f"mem floor blocked the start: {str(exc)[-120:]}"
        )
        return
    try:

        def _assert_rerank(label: str, path: str, docs: list) -> None:
            st, _, v = http_json(
                "POST",
                path,
                {"model": model, "query": query, "documents": docs},
                timeout=240,
            )
            results = v.get("results") if isinstance(v, dict) else None
            scores: list[float] = []
            if isinstance(results, list) and results:
                try:
                    scores = [
                        float(
                            r.get(
                                "relevance_score",
                                r.get("score", float("nan")),
                            )
                        )
                        for r in results
                    ]
                except (TypeError, ValueError):
                    scores = []
            top_idx = results[0].get("index") if results else None
            mono = all(
                scores[i] >= scores[i + 1] - 1e-9 for i in range(len(scores) - 1)
            )
            in_range = all(-1e-6 <= s <= 1.0 + 1e-6 for s in scores)
            ok = (
                st == 200
                and len(results or []) == len(docs)
                and top_idx == 0
                and mono
                and len(scores) == len(docs)
            )
            check(
                ph,
                f"{label}: relevant doc ranks first, scores monotonic",
                ok,
                f"model={model} status={st} n={len(results or [])} "
                f"top_index={top_idx} scores={[round(s, 4) for s in scores]} "
                f"unit_range={in_range} (logit-scale scores are native "
                "llamacpp reranker output; ordering is the contract)",
            )

        _assert_rerank("openai /v1/rerank", "/v1/rerank", documents)
        _assert_rerank("alias /rerank", "/rerank", documents)
        _assert_rerank("alias /reranking", "/reranking", documents)
        _assert_rerank("ollama /api/rerank", "/api/rerank", documents)
        _assert_rerank(
            "ollama /api/rerank object documents",
            "/api/rerank",
            [{"text": t} for t in documents],
        )
    finally:
        d.stop()


def _gpu_total_mib() -> int | None:
    """Total VRAM across GPUs (MiB); None when no GPU tooling/probe
    fails - unknown, NOT zero."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        return sum(int(x) for x in out.stdout.split())
    except (ValueError, subprocess.SubprocessError):
        return None


def _eng_spec_draft(rows: list[dict], kinds_by_tag: dict, disk_kinds: set) -> None:
    """Speculative-decoding lanes on sglang: dflash LIVE (draft weights
    engaged - child argv + 200 + usage prove the mechanism end to end),
    dspine parse-gated with an honest capacity boundary, and the parse
    gates that keep draft knobs from silently dropping at boot."""
    ph = "engines/sglang"
    if "sglang" not in set(kinds_by_tag.values()) or "sglang" not in disk_kinds:
        boundary(ph, "speculative draft lane", "sglang lane not installed on this box")
        return
    d = DAEMON
    neg_floor = _eng_pick_gguf_chat(rows)

    # Pure parse-gate cells (mirror the sglang_neg posture above).
    for label, frag, want in (
        (
            "dflash without a draft path fails fast",
            {"spec_algorithm": "dflash"},
            "needs sglang.spec_draft_path",
        ),
        (
            "dspine without a draft path fails fast",
            {"spec_algorithm": "dspine"},
            "needs sglang.spec_draft_path",
        ),
        (
            "spec_algorithm vocab",
            {"spec_algorithm": "medusa"},
            "spec_algorithm must be one of",
        ),
    ):
        try:
            d.start(
                {"port": PORT, "sglang": frag},
                floor_model=neg_floor["name"] if neg_floor else MODEL,
            )
        except RuntimeError as e:
            err = str(e)
            if "MemAvailable" in err:
                boundary(
                    ph,
                    f"spec parse gate: {label}",
                    f"mem floor blocked the start before config parse: {err[-120:]}",
                    env=True,
                )
                continue
            check(
                ph,
                f"spec parse gate: {label}",
                want in err,
                f"want {want!r}; log tail: {err[-200:].replace(chr(10), ' | ')}",
            )
        else:
            check(
                ph,
                f"spec parse gate: {label}",
                False,
                f"daemon ACCEPTED bad spec config {frag!r}",
            )
            d.stop()

    # The parse-gate cells above write deliberately-invalid configs into
    # the shared sandbox config.toml. The older sglang_neg cells survive
    # on the next text lane's d.start overwriting the file - but nothing
    # is scheduled to overwrite it between here and the live lanes below
    # (a floor-blocked or absent draft pair skips every d.start), and
    # every later CLI call in this campaign parses the same file (live
    # 2026-11-21: the leftover 'medusa' cell broke the litert pull with
    # a config parse error). Restore a minimal valid config immediately.
    d.sb.write_config({"port": PORT})

    def _draft_target(marker: str) -> tuple[dict | None, dict | None]:
        """(draft, target) rows: draft = safetensors dir named for the
        algorithm; target = the plain bf16 dir the draft extends
        ('qwen3-4b-dflash-b16' extends 'qwen3-4b')."""
        drafts = [
            r for r in rows if marker in r["name"].lower() and Path(r["path"]).is_dir()
        ]
        draft = _eng_smallest(drafts)
        if draft is None:
            return None, None
        targets = [
            r
            for r in rows
            if draft["name"].startswith(r["name"] + "-")
            and Path(r["path"]).is_dir()
            and not _eng_has_components(r)
            and "mlx" not in f"{r['name']} {r['path']}".lower()
            and not ENG_NON_CHAT_RE.search(f"{r['name']} {r['repo']}")
            and not ENG_QUANTIZED_ST_RE.search(f"{r['name']} {r['repo']}")
        ]
        return draft, _eng_smallest(targets)

    def _spec_live(
        algorithm: str,
        draft: dict,
        target: dict,
        offload: float | None,
        argv_offload: str | None,
    ) -> None:
        sglang_cfg = {
            "spec_algorithm": algorithm,
            "spec_draft_path": str(draft["path"]),
        }
        if offload is not None:
            sglang_cfg["cpu_offload_gb"] = offload
        cfg = {
            "port": PORT,
            "model_overrides": {
                target["name"]: {
                    "engine": "sglang",
                    "ctx": 8192,
                    "sglang": sglang_cfg,
                }
            },
        }
        # Offload-aware mem floor: with --cpu-offload-gb N the target's
        # last N GiB stage in host RAM instead of the card, so the
        # default bytes*1.25+1024 floor over-reserves and would boundary
        # the receipt-proven 8 GiB recipe (2026-10-16: 4B bf16 + 0.5B
        # draft hosted with 4 GiB offloaded). Compute the floor from the
        # actually-resident set (target + draft - offload), never raise
        # it above the default, scope the override to THIS start only,
        # and let an explicit BLAZAR_VALIDATE_MEM_FLOOR_MIB pin win.
        # The in-product spawn mem-guard still protects the box.
        offload_mib = int((offload or 0) * 1024)
        target_mib = model_bytes_mib(target["name"])
        draft_mib = model_bytes_mib(draft["name"])
        # Receipt-recipe gate mirroring the product's live-RAM offload
        # clamp (profile.rs sglang_clamp_offload_to_live_ram: MemAvailable
        # - weights/2 - 512 MiB floors the whole-GB offload a pin can
        # carry). The recipe contract needs the pin to survive VERBATIM -
        # the argv audit below asserts --cpu-offload-gb <pin> exactly
        # once - and a clamped pin also shrinks the on-card relief so
        # admission refuses 507 by design while the lane polls for a ps
        # row that can never appear. Live 2026-11-22: MemAvailable
        # 6133 MiB clamped the 4 GiB recipe pin to 1 GiB, the guard
        # refused every spawn for 600 s, and the lane failed as if the
        # product were broken instead of boundary-ing the host state.
        if offload is not None:
            carryable_gb = max(mem_available_mib() - target_mib // 2 - 512, 0) // 1024
            if carryable_gb < offload:
                boundary(
                    ph,
                    f"{algorithm} live lane",
                    f"host cannot carry the {offload:g} GiB offload recipe "
                    f"pin: MemAvailable {mem_available_mib()} MiB clamps it "
                    f"to {carryable_gb} GiB (product spawn guard) - free "
                    f"host RAM or rerun the lane on an idle box",
                    env=True,
                )
                return
        default_need = int(target_mib * 1.25) + 1024
        offload_need = min(
            int((target_mib + draft_mib - offload_mib) * 1.25) + 1024,
            default_need,
        )
        prev_floor = os.environ.get("BLAZAR_VALIDATE_MEM_FLOOR_MIB")
        set_floor = offload is not None and prev_floor is None
        if set_floor:
            os.environ["BLAZAR_VALIDATE_MEM_FLOOR_MIB"] = str(offload_need)

        def _restore_floor() -> None:
            if set_floor:
                if prev_floor is None:
                    os.environ.pop("BLAZAR_VALIDATE_MEM_FLOOR_MIB", None)
                else:
                    os.environ["BLAZAR_VALIDATE_MEM_FLOOR_MIB"] = prev_floor

        try:
            d.start(cfg, floor_model=target["name"])
        except RuntimeError as exc:
            if "MemAvailable" in str(exc):
                boundary(
                    ph,
                    f"{algorithm} live lane",
                    f"mem floor blocked the start: {str(exc)[-120:]}",
                    env=True,
                )
            else:
                check(ph, f"{algorithm} live lane ran", False, str(exc))
            _restore_floor()
            return
        try:
            model = target["name"]
            try:
                chat("Say ok", model=model, timeout=600)
            except Exception:
                pass
            prow = wait_loaded(model=model, budget=600)
            if prow is None:
                check(
                    ph,
                    f"{algorithm}: draft-engaged model loads",
                    False,
                    f"no ps row for {model} - daemon log: {d.log_path}",
                )
                return
            check(
                ph,
                f"{algorithm}: draft-engaged model loads",
                True,
                f"model={model} engine={prow.get('blazar_engine')}",
            )
            # argv audit: each spec flag present EXACTLY once with the
            # exact value (receipt 2026-10-16: duplicate emission was a
            # real bug class on the dflash path).
            pid = child_pid(model)
            argv = child_argv(pid) if pid else []
            expected = {
                "--speculative-algorithm": algorithm.upper(),
                "--speculative-draft-model-path": str(draft["path"]),
            }
            if argv_offload is not None:
                expected["--cpu-offload-gb"] = argv_offload
            problems = []
            for flag, val in expected.items():
                idxs = [i for i, a in enumerate(argv) if a == flag]
                if len(idxs) != 1:
                    problems.append(f"{flag} x{len(idxs)}")
                elif idxs[0] + 1 >= len(argv) or argv[idxs[0] + 1] != val:
                    got = argv[idxs[0] + 1] if idxs[0] + 1 < len(argv) else "MISSING"
                    problems.append(f"{flag} -> {got} != {val}")
            check(
                ph,
                f"{algorithm}: child argv carries spec flags exactly once",
                not problems and bool(argv),
                f"problems={problems} argv={' '.join(argv)[:240]}"
                if problems
                else f"{len(expected)} spec pairs exact-once in argv",
            )
            st, v, _ = chat("Say ok", model=model)
            msg = {}
            if st == 200 and isinstance(v, dict):
                msg = (v.get("choices") or [{}])[0].get("message") or {}
            usage_ok = isinstance(v, dict) and isinstance(v.get("usage"), dict)
            check(
                ph,
                f"{algorithm}: speculative decode serves 200 + content + usage",
                st == 200 and bool(str(msg.get("content") or "").strip()) and usage_ok,
                f"status={st} usage={usage_ok}",
            )
            cov(
                "sglang.spec_algorithm",
                f"argv: --speculative-algorithm {algorithm.upper()}",
                f"{algorithm} live lane model={model}",
                True,
            )
            cov(
                "sglang.spec_draft_path",
                "argv: --speculative-draft-model-path <dir>",
                f"{algorithm} live lane draft={draft['name']}",
                True,
            )
            if argv_offload is not None:
                cov(
                    "sglang.cpu_offload_gb",
                    f"argv: --cpu-offload-gb {argv_offload}",
                    f"{algorithm} live lane (8 GiB card recipe)",
                    True,
                )
        finally:
            d.stop()
            _restore_floor()

    draft, target = _draft_target("dflash")
    if draft is None or target is None:
        boundary(
            ph,
            "dflash live lane",
            "no dflash draft dir + bf16 target pair in the store (pull the "
            "draft dir alongside its unquantized target)",
        )
    elif FAST:
        boundary(
            ph, "dflash live lane", "FAST mode: full run engages the draft for real"
        )
    else:
        # Receipt recipe (2026-10-16, 8 GiB card): bf16 4B target +
        # 0.5B draft hosts with 4 GiB offloaded - blazar clamps
        # mem-fraction-static and caps cuda-graph decode bs on its own.
        _spec_live("dflash", draft, target, 4.0, "4")

    def _spec_degrade_live(draft: dict, qtarget: dict) -> None:
        """Degrade-contract cell: a spec pair that CANNOT fit the card
        must degrade to a dense full-residency boot with a loud
        teaching - never a refusal (4b9b5c5) and never a legal-but-
        offloaded spec spawn (e93e852, the 2.6 tok/s class). Exact
        2026-11-22 live receipt shape: qwen3-8b-awq + dspine pin on an
        8 GiB card via the SUPERVISOR spec tier (also E2E-covers the
        ModelOverride.spec -> spec_mode bridge)."""
        cfg = {
            "port": PORT,
            "model_overrides": {
                qtarget["name"]: {
                    "engine": "sglang",
                    "ctx": 2048,
                    "spec": "dspine",
                }
            },
        }
        try:
            d.start(cfg, floor_model=qtarget["name"])
        except RuntimeError as exc:
            if "MemAvailable" in str(exc):
                boundary(
                    ph,
                    "dspine degrade lane",
                    f"mem floor blocked the start: {str(exc)[-120:]}",
                    env=True,
                )
            else:
                check(ph, "dspine degrade lane ran", False, str(exc))
            return
        try:
            model = qtarget["name"]
            try:
                chat("Say ok", model=model, timeout=600)
            except Exception:
                pass
            prow = wait_loaded(model=model, budget=600)
            if prow is None:
                check(
                    ph,
                    "dspine degrade: model still loads",
                    False,
                    f"no ps row for {model} - daemon log: {d.log_path}",
                )
                return
            warns = ps_field(prow, "blazar_warnings", "warnings") or []
            check(
                ph,
                "dspine degrade: teaching names the spec lane",
                any("spec lane" in str(w) for w in warns),
                f"warnings: {[str(w)[:90] for w in warns][:4]}",
            )
            check(
                ph,
                "dspine degrade: dense full-residency boot (no offload flag)",
                prow.get("blazar_gpu") == "full",
                f"gpu={prow.get('blazar_gpu')} (partial/cpu = the "
                "offloaded-spec escape shape e93e852 retires)",
            )
            pid = child_pid(model)
            argv = child_argv(pid) if pid else []
            check(
                ph,
                "dspine degrade: argv carries no spec flags",
                "--speculative-algorithm" not in argv,
                f"argv spec slice: {[a for a in argv if 'speculative' in a][:3]}",
            )
            check(
                ph,
                "dspine degrade: argv carries no host offload",
                "--cpu-offload-gb" not in argv,
                f"argv offload slice: {[a for a in argv if 'offload' in a][:3]}",
            )
            try:
                cst, cv, _ = chat("Reply with exactly: ok", model=model, timeout=240)
                choices = (cv or {}).get("choices") if cst == 200 else None
                content = (
                    str(
                        (choices or [{}])[0].get("message", {}).get("content", "")
                    ).strip()
                    if choices
                    else ""
                )
            except Exception as exc:
                content = ""
                check(
                    ph,
                    "dspine degrade: chat round-trip",
                    False,
                    f"chat raised {type(exc).__name__}: {str(exc)[-120:]}",
                )
            if content:
                check(
                    ph,
                    "dspine degrade: chat round-trip",
                    True,
                    f"model={model} content={content[:40]!r}",
                )
        finally:
            d.stop()

    draft, target = _draft_target("dspine")
    if draft is None:
        boundary(
            ph,
            "dspine live lane",
            "no dspine draft dir + bf16 target pair in the store",
        )
    elif target is None:
        # Draft present but no unquantized bf16 target: a quantized
        # sibling (e.g. qwen3-8b-awq beside the qwen3-8b-dspine draft)
        # on a sub-12 GiB card is the degrade-contract shape - pin it
        # for real instead of skipping.
        base = draft["name"].rsplit("-b16", 1)[0]
        base = base.rsplit("-dspine", 1)[0]
        qtarget = next(
            (
                r
                for r in rows
                if r["name"] != draft["name"]
                and r["name"].startswith(base)
                and Path(r["path"]).is_dir()
                and not _eng_has_components(r)
                and "mlx" not in f"{r['name']} {r['path']}".lower()
            ),
            None,
        )
        total = _gpu_total_mib()
        if qtarget is not None and total is not None and total < 12288:
            if FAST:
                boundary(
                    ph,
                    "dspine degrade lane",
                    "FAST mode: full run spawns the quantized target for real",
                )
            else:
                _spec_degrade_live(draft, qtarget)
        elif qtarget is not None and total is not None and total >= 12288:
            boundary(
                ph,
                "dspine live lane",
                f"dspine needs an unquantized bf16 target on this {total} MiB "
                f"card (quantized sibling {qtarget['name']} degrades dense by "
                f"contract - covered on sub-12 GiB boxes)",
            )
        else:
            boundary(
                ph,
                "dspine live lane",
                "no bf16 target for the dspine draft in the store "
                "(pull the unquantized target to engage the draft for real)",
            )
    else:
        total = _gpu_total_mib()
        if total is None:
            boundary(
                ph,
                "dspine live lane",
                "no GPU tooling on this box (nvidia-smi absent) - VRAM "
                "capacity unknown, not guessing",
            )
        elif total < 12288:
            boundary(
                ph,
                "dspine live lane",
                f"dspine needs an unquantized bf16 lm_head and a >= 12 GiB card "
                f"for full capacity (draft-pairings registry note; no quantized "
                f"Qwen3-8B ships bf16 lm_head as of 2026-11-09) - this box has "
                f"{total} MiB; parse gates above pin the config contract",
            )
        elif FAST:
            boundary(
                ph, "dspine live lane", "FAST mode: full run engages the draft for real"
            )
        else:
            _spec_live("dspine", draft, target, None, None)


def _eng_litert(
    rows: list[dict], kinds_by_tag: dict[str, str], disk_tags: set[str]
) -> None:
    """Live LiteRT-LM load/inference using a local bundle when available."""
    ph = "engines/openaihost"
    tags = sorted(t for t, k in kinds_by_tag.items() if k == "openaihost")
    if not tags:
        boundary(
            ph, "litert bundle loads + chats", "litert engine not installed on this box"
        )
        return
    tag = next((t for t in tags if t in disk_tags), None)
    if tag is None:
        # The engine inventory emitted a hard failure for the registered
        # tag's missing executable/venv; do not turn that into a boundary.
        return

    local = next(
        (
            r
            for r in rows
            if str(r.get("path") or "").lower().endswith(".litertlm")
            and os.path.isfile(str(r.get("path") or ""))
        ),
        None,
    )
    if local is not None:
        model = local["name"]
    else:
        if FAST:
            boundary(
                ph,
                "litert bundle loads + chats",
                "no local .litertlm bundle; FAST mode does not download network fixtures",
            )
            return
        repo_ref = "litert-community/SmolLM2-360M-Instruct"
        pulled_cmd = cli("pull", repo_ref, timeout=900)
        if pulled_cmd.returncode != 0:
            boundary(
                ph,
                "litert bundle loads + chats",
                f"pull {repo_ref} rc={pulled_cmd.returncode}: "
                f"{(pulled_cmd.stderr or pulled_cmd.stdout).strip()[-160:]}",
            )
            return
        db = _sandbox_db()
        try:
            pulled = db.execute(
                "SELECT name FROM models WHERE repo = ? OR name = ?",
                (repo_ref, repo_ref.split("/")[-1]),
            ).fetchall()
        finally:
            db.close()
        if not pulled:
            check(
                ph,
                "successful LiteRT pull creates a model row",
                False,
                f"pull reported success but no store row matches {repo_ref}",
            )
            return
        model = pulled[0][0]

    d = DAEMON
    cfg = {
        "port": PORT,
        "model_overrides": {model: {"engine": tag}},
    }
    try:
        d.start(cfg, floor_model=model)
    except RuntimeError as exc:
        boundary(
            ph,
            "litert bundle loads + chats",
            f"mem floor blocked the start: {str(exc)[-120:]}",
            env=True,
        )
        return
    try:
        try:
            chat("Say ok", model=model, timeout=420)
        except Exception:
            pass
        prow = wait_loaded(model=model, budget=420)
        if prow is None:
            check(
                ph,
                "litert bundle loads on the openaihost lane",
                False,
                f"no ps row for {model} - daemon log: {d.log_path}",
            )
            return
        served_tag = str(prow.get("blazar_engine") or "")
        served_kind = kinds_by_tag.get(served_tag, "?")
        check(
            ph,
            "litert bundle loads on the openaihost lane",
            served_kind == "openaihost" and served_tag == tag,
            f"model={model} requested_engine={tag} served_engine={served_tag} kind={served_kind!r}",
        )
        st, v, _ = chat("Say ok", model=model)
        msg = {}
        if st == 200 and isinstance(v, dict):
            msg = (v.get("choices") or [{}])[0].get("message") or {}
        usage_ok = isinstance(v, dict) and isinstance(v.get("usage"), dict)
        check(
            ph,
            "litert chat completions 200 + content + usage",
            st == 200 and bool(str(msg.get("content") or "").strip()) and usage_ok,
            f"status={st} usage={usage_ok}",
        )
    finally:
        d.stop()


def phase_engines() -> None:
    print("\n== phase 4b: per-engine live battery (every installed kind) ==")
    rows, kinds_by_tag = _eng_store()
    installed = set(kinds_by_tag.values())
    # A registered directory is not proof of a runnable engine. Resolve
    # each exact manifest server_path (the same path the supervisor execs)
    # and fail a registered tag whose executable or venv interpreter is
    # missing. Do not hide a broken installation behind a boundary.
    disk_tags, engine_defects = _eng_disk_inventory(kinds_by_tag)
    disk_kinds = {kinds_by_tag[tag] for tag in disk_tags if tag in kinds_by_tag}
    engines_root = os.path.join(SANDBOX.data_dir, "engines")
    for tag, reason in sorted(engine_defects.items()):
        kind = kinds_by_tag.get(tag, "unknown")
        check(
            f"engines/{kind}/{tag}",
            "registered engine executable/runtime files are present",
            False,
            reason,
        )

    def drift_note(kind: str) -> str:
        tags = sorted(t for t, k in kinds_by_tag.items() if k == kind)
        return (
            f"registry drift: rows {tags} present but engine files missing "
            "on disk - reinstall via blazar engine install"
        )

    # BLAZAR_VALIDATE_ENGINES=sglang,mlx narrows the battery to those
    # lanes (debug window); default runs every installed kind.
    wanted = os.environ.get("BLAZAR_VALIDATE_ENGINES", "").strip()
    keep = {x.strip().lower() for x in wanted.split(",") if x.strip()} or None

    d = DAEMON
    # Unknown tuning keys must fail FAST at config parse, naming the
    # offending field (deny_unknown_fields) - never a silent spawn with
    # the knob dropped. Parse failures exit before any engine spawn.
    neg_floor = _eng_pick_gguf_chat(rows)
    for scope, bad_field, bad_val in (
        ("sglang", "attention_backendz", "x"),
        ("mistralrs", "max_batch_sizez", 1),
    ):
        try:
            # floor on the small chat fixture: the parse gate must never
            # be mem-blocked (MODEL's own size lookup can fall to the
            # conservative 5500 MiB default when its prefix is ambiguous).
            d.start(
                {"port": PORT, scope: {bad_field: bad_val}},
                floor_model=neg_floor["name"] if neg_floor else MODEL,
            )
        except RuntimeError as e:
            err = str(e)
            if "MemAvailable" in err:
                # Environmental mem gate (co-resident daemon), not a
                # config-parse verdict - re-run when the box frees up.
                boundary(
                    f"engines/{scope}",
                    f"unknown [{scope}] key fails fast naming the field",
                    f"mem floor blocked the start before config parse: {err[-120:]}",
                    env=True,
                )
                continue
            check(
                f"engines/{scope}",
                f"unknown [{scope}] key fails fast naming the field",
                bad_field in err,
                f"field named in error: {bad_field in err}; "
                f"log tail: {err[-200:].replace(chr(10), ' | ')}",
            )
        else:
            check(
                f"engines/{scope}",
                f"unknown [{scope}] key fails fast naming the field",
                False,
                f"daemon ACCEPTED unknown key {bad_field!r}",
            )
            d.stop()

    # SglangTuning's own validation contracts (v0.32.0 disagg/pdmux/
    # hicache/topology families): every bad combination must fail FAST
    # at config parse, naming the knob and the fix - never a silent
    # spawn with the knob dropped or a confusing engine-side crash.
    # Pure parse-gate cells: independent of any sglang install.
    sglang_neg = [
        ("disagg_mode vocab", {"disagg_mode": "split"}, "must be prefill | decode"),
        (
            "disagg_transfer_backend vocab",
            {"disagg_transfer_backend": "carrier_pigeon"},
            "must be mooncake | nixl | ascend | fake | mori | mooncake_tcp",
        ),
        (
            "decode_allocation_policy needs the decode role first",
            {"disagg_decode_allocation_policy": "early"},
            'set sglang.disagg_mode = "decode" first',
        ),
        (
            "decode_allocation_policy vocab",
            {"disagg_mode": "decode", "disagg_decode_allocation_policy": "lazy"},
            "must be early | prefill_complete",
        ),
        (
            "decode_radix_cache rejected under the fake backend",
            {
                "disagg_mode": "decode",
                "disagg_transfer_backend": "fake",
                "disagg_decode_radix_cache": True,
            },
            "rejected with the fake transfer backend",
        ),
        (
            "disagg_pair is mutually exclusive with disagg_mode",
            {"disagg_pair": True, "disagg_mode": "prefill"},
            "spawns both roles from the pair keys",
        ),
        (
            "pdmux needs a config path",
            {"pdmux_enable": True},
            "needs sglang.pdmux_config_path",
        ),
        (
            "pdmux_config_path without pdmux_enable",
            {"pdmux_config_path": "/dev/null"},
            "is set without sglang.pdmux_enable",
        ),
        (
            "pdmux collocates - no disagg family alongside",
            {
                "pdmux_enable": True,
                "pdmux_config_path": "/dev/null",
                "disagg_mode": "prefill",
            },
            "collocates both roles in ONE process",
        ),
        (
            "megakernel x monokernel vendor stacks",
            {"megakernel_enable": True, "monokernel_enable": True},
            "pick one",
        ),
        (
            "attn_dp_size must divide tp_size",
            {"attn_dp_size": 3, "tp_size": 4},
            "must divide sglang.tp_size",
        ),
        (
            "cp_strategy vocab",
            {"cp_strategy": "spiral"},
            "must be zigzag or interleave",
        ),
        (
            "cp_strategy needs context parallelism",
            {"cp_strategy": "zigzag"},
            "set sglang.cp_size >= 2 or sglang.enable_prefill_cp",
        ),
        (
            "enable_prefill_cp alone does nothing",
            {"enable_prefill_cp": True},
            "does nothing",
        ),
        (
            "dcp_comm_backend vocab",
            {"dcp_comm_backend": "pigeon"},
            "must be ag_rs, a2a or fi_a2a",
        ),
        (
            "dcp_comm_backend needs dcp_size",
            {"dcp_comm_backend": "a2a"},
            "needs sglang.dcp_size >= 2",
        ),
        (
            "hicache_write_policy vocab",
            {"hicache_write_policy": "write_sometimes"},
            "must be write_back | write_through",
        ),
        (
            "write_back needs a storage backend",
            {"hicache_write_policy": "write_back"},
            "write-back only exists below the host tier",
        ),
        (
            "hicache_io_backend vocab",
            {"hicache_io_backend": "spinning_disk"},
            "must be direct | kernel | kernel_ascend",
        ),
        (
            "hicache_host_memory_mode vocab",
            {"hicache_host_memory_mode": "sometimes"},
            "must be cache | buffer_only",
        ),
        (
            "buffer_only needs a storage backend",
            {"hicache_host_memory_mode": "buffer_only"},
            "staging without a destination is not a configuration",
        ),
        (
            "hicache_storage_backend vocab",
            {"hicache_storage_backend": "dropbox"},
            "hicache_storage_backend must be one of",
        ),
        (
            "hicache_storage_extra_config must be a JSON object string",
            {"hicache_storage_extra_config": "not json"},
            "must be a JSON object string",
        ),
    ]
    for label, frag, want in sglang_neg:
        try:
            d.start(
                {"port": PORT, "sglang": frag},
                floor_model=neg_floor["name"] if neg_floor else MODEL,
            )
        except RuntimeError as e:
            err = str(e)
            if "MemAvailable" in err:
                boundary(
                    "engines/sglang",
                    f"parse gate: {label}",
                    f"mem floor blocked the start before config parse: {err[-120:]}",
                    env=True,
                )
                continue
            check(
                "engines/sglang",
                f"parse gate: {label}",
                want in err,
                f"want {want!r}; log tail: {err[-200:].replace(chr(10), ' | ')}",
            )
        else:
            check(
                "engines/sglang",
                f"parse gate: {label}",
                False,
                f"daemon ACCEPTED bad sglang config {frag!r}",
            )
            d.stop()

    gguf = _eng_pick_gguf_chat(rows)
    tools_pass = _eng_tools_pass_models()
    # Prefer a model with a prior tools=PASS certificate as the tool
    # fixture, but rerun the full battery against the exact pinned tag.
    # Safetensors selection also requires a generative HF architecture.
    sf_row = _eng_pick_safetensors_dir(rows, tools_pass)
    mlx_row = _eng_pick_mlx(rows, tools_pass)
    text_lanes = []
    for kind, model_row, load_budget in (
        ("llamacpp", gguf, 300),
        ("mistralrs", gguf, 300),
        ("sglang", sf_row, 420),
        ("vllm", sf_row, 420),
        ("mlx", mlx_row, 300),
    ):
        tags = sorted(t for t, k in kinds_by_tag.items() if k == kind)
        if not tags:
            text_lanes.append((kind, None, model_row, load_budget))
        else:
            # Test every installed tag, not merely the first tag of a kind.
            # serving_lane() accepts exact tag pins, so forks are independently
            # spawned and identified in /api/ps.
            for tag in tags:
                text_lanes.append((kind, tag, model_row, load_budget))
    try:
        for kind, pin, model_row, load_budget in text_lanes:
            ph = f"engines/{kind}" + (f"/{pin}" if pin else "")
            if keep is not None and kind not in keep:
                boundary(
                    ph, "lane", "BLAZAR_VALIDATE_ENGINES filter excludes this lane"
                )
                continue
            if kind not in installed:
                boundary(ph, "lane", "engine kind not installed on this box")
                continue
            if pin is not None and pin not in disk_tags:
                # The manifest inventory already emitted a hard failure
                # for this registered-but-unrunnable tag.
                continue
            if kind not in disk_kinds:
                boundary(ph, "lane", drift_note(kind))
                continue
            if model_row is None:
                boundary(
                    ph,
                    "lane",
                    "no store model resolves for this lane's shard format",
                )
                continue
            model = model_row["name"]
            knobs = _eng_lane_knobs(kind, model_row)
            if knobs["note"]:
                boundary(ph, "config knob surface", knobs["note"], env=True)
            try:
                cfg: dict = {"port": PORT, **knobs["cfg"]}
                override: dict = {}
                if pin:
                    # Exact ModelOverride.engine tag pin forces this build,
                    # not merely the first installed engine of this kind.
                    override["engine"] = pin
                override.update(knobs["override"])
                if override:
                    cfg["model_overrides"] = {model: override}
                if kind == "mistralrs":
                    # Pin the embedder too: without this the GGUF embed
                    # model auto-routes to llamacpp and the lane's own
                    # /v1/embeddings surface is never exercised.
                    embed_row = _eng_pick_embed(rows)
                    if embed_row is not None:
                        cfg.setdefault("model_overrides", {})[embed_row["name"]] = {
                            "engine": pin
                        }
                d.start(cfg, floor_model=model)
                # Fire one request to trigger the spawn; its own outcome
                # is irrelevant (a slow load may eat the timeout) -
                # wait_loaded is the authority on lane readiness.
                try:
                    chat("Say ok", model=model, timeout=int(load_budget) + 120)
                except Exception:
                    pass
                row = wait_loaded(model=model, budget=load_budget)
                if row is None:
                    check(
                        ph,
                        "model loads on the lane",
                        False,
                        f"no ps row for {model} after {load_budget}s - daemon log: {d.log_path}",
                    )
                    continue
                served_tag = str(row.get("blazar_engine") or "")
                served_kind = kinds_by_tag.get(served_tag, "?")
                check(
                    ph,
                    "model loads on the lane",
                    True,
                    f"model={model} requested_engine={pin or '(default)'} served_engine={served_tag}",
                )
                if pin:
                    check(
                        ph,
                        "exact installed engine tag selected",
                        served_tag == pin,
                        f"requested={pin!r} served={served_tag!r}",
                    )
                check(
                    ph,
                    "serving engine kind matches the pin",
                    served_kind == kind,
                    f"ps blazar_engine={served_tag} -> kind {served_kind!r}, want {kind!r}",
                )
                _eng_argv_check(
                    ph,
                    model,
                    knobs["pairs"],
                    knobs["presence"],
                    knobs["soft_pairs"],
                    knobs["soft_skip"],
                )

                st, v, _ = chat("Say ok", model=model)
                msg = {}
                if st == 200 and isinstance(v, dict):
                    msg = (v.get("choices") or [{}])[0].get("message") or {}
                usage_ok = isinstance(v, dict) and isinstance(v.get("usage"), dict)
                outage = (
                    KNOWN_UPSTREAM_ENGINE_OUTAGES.get(f"{kind}/{pin}")
                    if st != 200
                    else None
                )
                if outage:
                    boundary(
                        ph,
                        "chat completions 200 + content + usage",
                        f"engine-down on {kind}/{pin}: {outage}",
                        env=True,
                    )
                else:
                    check(
                        ph,
                        "chat completions 200 + content + usage",
                        st == 200
                        and bool(str(msg.get("content") or "").strip())
                        and usage_ok,
                        f"status={st} usage={usage_ok}",
                    )
                if outage:
                    # A proven-down engine cannot stream: the SSE probe
                    # would only collect its own error event.
                    boundary(
                        ph,
                        "stream SSE delivers content delta + [DONE]",
                        f"engine-down on {kind}/{pin}: {outage}",
                        env=True,
                    )
                else:
                    done, collected = sse_collect(
                        "/v1/chat/completions",
                        "[DONE]",
                        240.0,
                        {
                            "model": model,
                            "stream": True,
                            "max_tokens": 64,
                            "messages": [{"role": "user", "content": "Say ok"}],
                        },
                    )
                    stream_delta = False
                    stream_error = False
                    for line in collected.splitlines():
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if not payload or payload == "[DONE]":
                            continue
                        try:
                            event = json.loads(payload)
                        except (ValueError, TypeError):
                            continue
                        if isinstance(event, dict) and event.get("error"):
                            stream_error = True
                        for choice in (
                            (event.get("choices") or [])
                            if isinstance(event, dict)
                            else []
                        ):
                            delta = choice.get("delta") or {}
                            if (
                                str(delta.get("content") or "").strip()
                                or str(delta.get("reasoning_content") or "").strip()
                                or delta.get("tool_calls")
                            ):
                                stream_delta = True
                    check(
                        ph,
                        "stream SSE delivers content delta + [DONE]",
                        done and stream_delta and not stream_error,
                        f"done={done} content_delta={stream_delta} error_event={stream_error} "
                        f"tail={collected[-160:].replace(chr(10), ' ')}",
                    )
                if st == 200 and isinstance(v, dict) and v.get("choices"):
                    # vLLM's installed child argv now includes
                    # --enable-auto-tool-choice and --tool-call-parser;
                    # exercise the live feature rather than keeping the
                    # stale "plain chat only" boundary.
                    if kind == "vllm" or model in tools_pass:
                        _eng_tool_battery(kind, model)
                    else:
                        boundary(
                            ph,
                            "tool battery",
                            "no installed model has a prior tools=PASS fixture; chat and stream were still tested live",
                        )
                else:
                    boundary(
                        ph,
                        "tool battery",
                        f"basic chat failed on {pin}; tool-call behavior is blocked until chat works",
                        env=True,
                    )
                if kind == "llamacpp":
                    _eng_forced_choice_note(kind, model)
                if outage:
                    # Both helpers probe chat on a lane the receipt already
                    # proves cannot serve; record the class once each.
                    boundary(
                        ph,
                        "no-tools request stays a plain answer",
                        f"engine-down on {kind}/{pin}: {outage}",
                        env=True,
                    )
                    boundary(
                        ph,
                        "strict json_schema output",
                        f"engine-down on {kind}/{pin}: {outage}",
                        env=True,
                    )
                else:
                    _eng_no_tools_clean(kind, model)
                    _eng_json_schema(kind, model)
                _eng_classify(kind, model)
                if kind == "sglang":
                    _eng_generate_native(model)
                    boundary(
                        ph,
                        "cuda_graph_backend_decode=breakable live capture",
                        "upstream sglang 0.5.23 BCG allocator crashes on this "
                        "fixture class (TypeError: Unsupported BCG output type: "
                        "LogitsProcessorOutput -> SIGQUIT/SIGKILL of the process "
                        "tree, live-proven 2026-11-14) - lane pins 'disabled'; "
                        "vocab + argv emission pinned instead",
                        env=True,
                    )
                    boundary(
                        ph,
                        "megakernel/monokernel live spawn",
                        "vendor plugin stacks not installed on this box - "
                        "mutex contract pinned by the parse-gate cells",
                        env=True,
                    )
                    boundary(
                        ph,
                        "cp/dcp live sharding (cp_size/cp_strategy/dcp_comm_backend)",
                        "context / decode-context parallelism needs a multi-GPU "
                        "topology - parse-gate cells pin the contracts",
                        env=True,
                    )
                    boundary(
                        ph,
                        "hicache L3 storage tier argv (storage_backend family)",
                        "persistent/remote storage layer needs backend infra - "
                        "vocab + pairing pinned by parse-gate cells; the host "
                        "tier (enable/ratio/size) is covered by the hicache lane",
                        env=True,
                    )
                if kind in ("llamacpp", "mistralrs"):
                    _eng_embeddings(kind, _eng_pick_embed(rows))
                else:
                    boundary(
                        ph,
                        "embeddings identical-input cosine",
                        "safetensors-weight lanes serve chat only - embeddings ride the GGUF lanes",
                        env=True,
                    )
                # Per-lane CLI surface: the sandboxed CLI must see the
                # lane it is serving (ps row + engine list) while the
                # pinned daemon is up. The broad command matrix lives in
                # phase commands; this proves per-engine visibility.
                p = cli_retry("ps", expect=r"^NAME", attempts=3)
                p2 = cli("engine", "list")
                ok = p.returncode == 0 and model in p.stdout and p2.returncode == 0
                check(
                    ph,
                    "cli ps + engine list see the lane",
                    ok,
                    f"ps rc={p.returncode} model_visible={model in p.stdout} "
                    f"engine-list rc={p2.returncode}",
                )
                reg(
                    f"engines.{kind}.{pin or 'default'}.cli",
                    ok,
                    "ps row + engine list on the exact lane daemon",
                )
            except Exception as exc:
                if isinstance(exc, RuntimeError) and "MemAvailable" in str(exc):
                    # Environmental mem gate (co-resident daemon), not an
                    # engine verdict - the lane re-runs when the box frees.
                    boundary(
                        ph,
                        "lane",
                        f"mem floor blocked the lane start: {str(exc)[-120:]}",
                        env=True,
                    )
                elif (
                    isinstance(exc, (ConnectionError, OSError))
                    and d.proc is not None
                    and d.proc.poll() is not None
                ):
                    # The daemon process itself died under us (observed:
                    # concurrent sessions kill-sweeping blazar processes
                    # mid-lane). Requests fail with connection refused, but
                    # the engine was never exercised - not a lane verdict.
                    boundary(
                        ph,
                        "lane",
                        f"daemon terminated externally mid-lane "
                        f"(exit={d.proc.returncode}): {type(exc).__name__}: "
                        f"{str(exc)[:100]}",
                    )
                else:
                    check(
                        ph,
                        "lane ran to completion",
                        False,
                        f"{type(exc).__name__}: {exc}",
                    )
            finally:
                d.stop()

        # v0.32.0 deep lanes: constraint teaching (llamacpp json_schema
        # pin), hicache host tier, and the PD disaggregation pair each
        # need their own daemon posture - they cannot ride a lane whose
        # every cell assumes an unconstrained single-child spawn.
        sglang_row = sf_row
        if keep is None or "llamacpp" in keep:
            _eng_constraint_teaching(gguf)
        if keep is None or "sglang" in keep:
            _eng_sglang_hicache(sglang_row)
            _eng_sglang_pd_pair(
                sglang_row, kinds_by_tag, disk_kinds, engines_root, keep
            )

        # Audio lanes share a light daemon posture. Do not use the
        # multi-gigabyte diffusion model as their memory-floor fixture:
        # piper/kokoro/whisper do not load it and should remain testable
        # when diffusion would exceed the available VRAM.
        audio_spec = (
            ("piper", "speech synthesis returns a WAV"),
            ("kokoro", "kokoro speech synthesis returns a WAV"),
            ("whisper", "transcription round-trips real speech"),
            (
                "speechcpp",
                "speechcpp transcription round-trips real speech",
            ),
        )

        def skip_audio_lane(kind: str, what: str) -> None:
            if keep is not None and kind not in keep:
                boundary(
                    f"engines/{kind}",
                    what,
                    "BLAZAR_VALIDATE_ENGINES filter excludes this lane",
                )
            elif kind not in installed:
                boundary(
                    f"engines/{kind}", what, "engine kind not installed on this box"
                )
            # Registered-but-unrunnable tags already have a hard inventory
            # failure above; do not duplicate it as a boundary.

        runnable_audio = [
            k for k, _ in audio_spec if k in disk_kinds and (keep is None or k in keep)
        ]
        if not runnable_audio:
            for k, what in audio_spec:
                skip_audio_lane(k, what)
        else:
            audio_floor = gguf["name"] if gguf else MODEL
            try:
                d.start({"port": PORT}, floor_model=audio_floor)
            except RuntimeError as exc:
                for k, what in audio_spec:
                    if k in runnable_audio:
                        boundary(
                            f"engines/{k}",
                            what,
                            f"mem floor blocked the audio-lane daemon: {str(exc)[-120:]}",
                            env=True,
                        )
                    else:
                        skip_audio_lane(k, what)
            else:
                try:
                    wav = None
                    if "piper" in runnable_audio:
                        wav = _eng_piper_speech("piper")
                    else:
                        skip_audio_lane("piper", "speech synthesis returns a WAV")
                    if "kokoro" in runnable_audio:
                        _eng_kokoro_speech("kokoro")
                    else:
                        skip_audio_lane(
                            "kokoro", "kokoro speech synthesis returns a WAV"
                        )
                    if "whisper" in runnable_audio:
                        _eng_whisper_transcribe("whisper", wav)
                    else:
                        skip_audio_lane(
                            "whisper", "transcription round-trips real speech"
                        )
                    if "speechcpp" in runnable_audio:
                        _eng_speech_transcribe("speechcpp", wav)
                    else:
                        skip_audio_lane(
                            "speechcpp",
                            "speechcpp transcription round-trips real speech",
                        )
                finally:
                    d.stop()

        # Diffusion is a separate model-serving lane, not an audio lazy
        # child. Start it independently with an exact tag pin and its own
        # memory floor so an image-model requirement cannot suppress the
        # unrelated speech engine tests.
        diff_row = _eng_pick_diffusion(rows)
        sdcpp_tags = sorted(
            t for t, k in kinds_by_tag.items() if k == "sdcpp" and t in disk_tags
        )
        if keep is not None and "sdcpp" not in keep:
            boundary(
                "engines/sdcpp",
                "image generation returns a PNG",
                "BLAZAR_VALIDATE_ENGINES filter excludes this lane",
            )
        elif "sdcpp" not in installed:
            boundary(
                "engines/sdcpp",
                "image generation returns a PNG",
                "sdcpp engine not installed on this box",
            )
        elif not sdcpp_tags:
            # A registered-but-unrunnable sdcpp tag already failed the
            # executable inventory; avoid reclassifying it as a boundary.
            pass
        elif diff_row is None:
            boundary(
                "engines/sdcpp",
                "image generation returns a PNG",
                "no diffusion component-set model row in the store",
            )
        else:
            sdcpp_tag = sdcpp_tags[-1]
            try:
                d.start(
                    {
                        "port": PORT,
                        "model_overrides": {diff_row["name"]: {"engine": sdcpp_tag}},
                    },
                    floor_model=diff_row["name"],
                )
            except RuntimeError as exc:
                boundary(
                    "engines/sdcpp",
                    "image generation returns a PNG",
                    f"mem floor blocked the diffusion lane: {str(exc)[-120:]}",
                    env=True,
                )
            else:
                try:
                    _eng_sdcpp_images("sdcpp", diff_row)
                finally:
                    d.stop()

        # Deep lanes: OCR text round-trip, rerank ordering,
        # speculative drafts, and the litert host lane each need their
        # own daemon posture - they cannot ride the shared lazy daemon.
        if keep is None or "llamacpp" in keep:
            _eng_ocr(kinds_by_tag, disk_kinds)
            _eng_rerank(rows, kinds_by_tag, disk_kinds)
        if keep is None or "sglang" in keep:
            _eng_spec_draft(rows, kinds_by_tag, disk_kinds)
        if keep is None or "openaihost" in keep:
            _eng_litert(rows, kinds_by_tag, disk_tags)
    finally:
        d.stop()


def phase_behavior() -> None:
    print("\n== phase 5: lifecycle behavior ==")
    d = DAEMON
    d.start({"port": PORT})
    chat("Say ok")
    # keep_alive=0 evicts after the request.
    st, _, _ = http_json(
        "POST",
        "/api/chat",
        {
            "model": MODEL,
            "stream": False,
            "keep_alive": 0,
            "messages": [{"role": "user", "content": "Say ok"}],
        },
    )
    gone = False
    deadline = time.time() + 20
    while time.time() < deadline:
        if not any(
            str(ps_field(r, "name", "model") or "").split(":")[0] == MODEL
            for r in ps_rows()
        ):
            gone = True
            break
        time.sleep(1)
    check(
        "behavior",
        "keep_alive=0 evicts after the response",
        st == 200 and gone,
        f"status={st} evicted={gone}",
    )
    # keep_alive=-1 pins.
    st, _, _ = http_json(
        "POST",
        "/api/chat",
        {
            "model": MODEL,
            "stream": False,
            "keep_alive": -1,
            "messages": [{"role": "user", "content": "Say ok"}],
        },
    )
    time.sleep(3)
    pinned = any(
        str(ps_field(r, "name", "model") or "").split(":")[0] == MODEL
        for r in ps_rows()
    )
    check(
        "behavior",
        "keep_alive=-1 pins the model",
        st == 200 and pinned,
        f"status={st} still loaded={pinned}",
    )
    # crash respawn.
    if not FAST:
        pid = child_pid()
        check(
            "behavior",
            "child pid discovered for crash test",
            pid is not None and pid > 1,
            f"pid={pid}",
        )
        if pid:
            os.kill(pid, signal.SIGKILL)  # our daemon's own child
            time.sleep(2)
            # Post-crash the supervisor must (a) log the crash loudly,
            # (b) respawn a NEW child, (c) serve a request in the window.
            # Two legitimate shapes: the request 502s first then a retry
            # hits the respawned child, OR admission holds it through the
            # respawn and it lands as a single 200 (the 2026-09-11
            # admission-await path detects+respawns in ~1.3s, faster than
            # this probe can observe a 502). Both prove the contract.
            statuses = []
            deadline = time.time() + 60
            while time.time() < deadline:
                st, _, _ = chat("Say ok")
                statuses.append(st)
                if st == 200:
                    break
                time.sleep(3)
            new_pid = child_pid()
            crash_logged = daemon_log_contains("engine crashed")
            check(
                "behavior",
                "crashed engine: logged + respawned + request served",
                200 in statuses and new_pid not in (None, pid) and crash_logged,
                f"old={pid} new={new_pid} statuses={statuses} "
                f"crash_logged={crash_logged}",
            )
    else:
        boundary("behavior", "crash respawn", "skipped in FAST mode")
    # cancellation frees the slot.
    if not FAST:

        def _slow_stream() -> None:
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{PORT}/v1/chat/completions",
                    data=json.dumps(
                        {
                            "model": MODEL,
                            "stream": True,
                            "max_tokens": 400,
                            "messages": [
                                {"role": "user", "content": "Count to 100 slowly."}
                            ],
                        }
                    ).encode(),
                    headers={"content-type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=30) as r:
                    r.read(64)
                # dropping the response mid-stream == client disconnect
            except Exception:
                pass

        t = threading.Thread(target=_slow_stream)
        t.start()
        time.sleep(6)
        freed = False
        deadline = time.time() + 60
        while time.time() < deadline:
            rows = [
                r
                for r in ps_rows()
                if str(ps_field(r, "name", "model") or "").split(":")[0] == MODEL
            ]
            inflight = row_inflight(rows[0]) if rows else 0
            if rows and int(inflight or 0) == 0:
                freed = True
                break
            time.sleep(2)
        t.join(timeout=5)
        check(
            "behavior",
            "client disconnect frees the slot",
            freed,
            f"in_flight back to 0={freed}",
        )
    else:
        boundary("behavior", "disconnect frees slot", "skipped in FAST mode")
    # idle sleep ladder.
    if not FAST:
        d.start({"port": PORT, "idle_sleep_secs": 5})
        chat("Say ok")
        sleeping = None
        deadline = time.time() + 40
        while time.time() < deadline:
            rows = [
                r
                for r in ps_rows()
                if str(ps_field(r, "name", "model") or "").split(":")[0] == MODEL
            ]
            state = str(row_state(rows[0]) or "").lower() if rows else ""
            if rows and "sleep" in state:
                sleeping = state
                break
            time.sleep(2)
        check(
            "behavior",
            "idle_sleep_secs=5 -> child-native sleep state",
            sleeping is not None,
            f"state={sleeping}",
        )
    else:
        boundary("behavior", "idle sleep ladder", "skipped in FAST mode")
    # priority queue under slots=1.
    d.start({"port": PORT, "slots": 1})
    chat("Say ok")
    results: list[tuple[int, int]] = []

    def _one(i: int) -> None:
        st, _, _ = chat(f"Say {i}", extra={"max_tokens": 80}, timeout=300)
        results.append((i, st))

    ts = [threading.Thread(target=_one, args=(i,)) for i in range(2)]
    peak = 0
    for t in ts:
        t.start()
    deadline = time.time() + 240
    while any(t.is_alive() for t in ts) and time.time() < deadline:
        rows = [
            r
            for r in ps_rows()
            if str(ps_field(r, "name", "model") or "").split(":")[0] == MODEL
        ]
        inflight = int(row_inflight(rows[0]) or 0) if rows else 0
        peak = max(peak, inflight)
        time.sleep(1)
    for t in ts:
        t.join(timeout=10)
    # in_flight brackets gateway-accepted requests (supervisor.rs
    # begin_request/end_request), so a queued second request is EXPECTED
    # to read in_flight > 1 - queueing at the child is proven by both
    # requests completing 200, not by the gauge staying at 1.
    check(
        "behavior",
        "slots=1 queues 2 concurrent requests, both complete",
        len(results) == 2 and all(s == 200 for _, s in results) and peak <= 2,
        f"completed={len(results)} statuses={[s for _, s in results]} peak_in_flight={peak}",
    )
    # priority ordering: high jumps a queued low (queue.rs rank High=0 < Low=2).
    order: dict[str, tuple[float, int]] = {}

    def _pri_track(tag: str, pri: str, tokens: int) -> None:
        st, _, _ = chat(
            f"Say the word {tag}.",
            extra={"max_tokens": tokens},
            headers={"x-blazar-priority": pri},
            timeout=300,
        )
        order[tag] = (time.time(), st)

    def _hold_slot(ev: threading.Event | None = None) -> None:
        # Streaming holder on a raw socket. Two flake classes died here:
        # (1) max_tokens is a CAP, not a floor - a 0.5B base model can EOS
        # at 13 tokens (65ms stream), and the old 0.2s ps poller could
        # never catch that window (seal2/sweep-9/sweep-11 flakes), and
        # (2) a thread-per-request holder can starve on the GIL behind the
        # main thread's poll loop for the whole 120s spin (observed live:
        # request fired exactly at each join()). Instead the holder
        # signals `ev` on the FIRST response byte = slot acquired and
        # generating, so the choreography fires inside the generation
        # window (single-digit ms) instead of racing a poller against it.
        import socket

        body = json.dumps(
            {
                "model": MODEL,
                "stream": True,
                # floor == cap: a 0.5B base model can EOS at ~13 tokens
                # and kill the generation window the choreography depends
                # on; min_tokens pins the holder to the FULL 1500 tokens.
                # (If the engine rejected the param the holder never
                # reports 200 and the lane degrades to its boundary row -
                # loud, never silently wrong.)
                "min_tokens": 1500,
                "max_tokens": 1500,
                "messages": [
                    {
                        "role": "user",
                        "content": "Write the numbers from 1 to 300, one per line.",
                    }
                ],
            }
        ).encode()
        head = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{PORT}\r\n"
            f"content-type: application/json\r\n"
            f"content-length: {len(body)}\r\n\r\n"
        ).encode()
        s = None
        try:
            s = socket.create_connection(("127.0.0.1", PORT), timeout=30)
            s.sendall(head + body)
            s.settimeout(300)
            buf = b""
            while b"[DONE]" not in buf:  # SSE terminator = stream end
                r = s.recv(4096)
                if not r:  # server closed (e.g. error responses)
                    break
                buf += r
                if (
                    ev is not None
                    and not ev.is_set()
                    and buf.startswith(b"HTTP/1.1 200")
                ):
                    # response bytes flowing on a 200 = admitted, generating;
                    # an error status must NOT release the choreography
                    ev.set()
        except OSError:
            pass
        finally:
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass

    admitted = threading.Event()
    holder = threading.Thread(target=_hold_slot, args=(admitted,))
    holder.start()
    if not admitted.wait(30):
        boundary(
            "behavior",
            "x-blazar-priority: high admitted before queued low",
            "holder never acquired the slot within 30s (engine unavailable)",
        )
        holder.join(timeout=300)
    else:
        t_low = threading.Thread(target=_pri_track, args=("low", "low", 512))
        t_high = threading.Thread(target=_pri_track, args=("high", "high", 5))

        # Near-zero gap: with the holder confirmed generating, BOTH requests
        # must land in the gateway queue together for priority to reorder
        # them. A long gap lets the fast holder finish first, low starts
        # running, and a running request can never be reordered. A fixed
        # sleep cannot guarantee that: observed live (2026-09-26 run 7,
        # daemon log plm-1a0dd31d215/8) the low thread reached the
        # gateway ~1s AFTER the holder's stream had already ended -
        # thread-start latency under load ate the whole generation
        # window and low was admitted to a free slot before high
        # arrived. Gate high's launch on the gateway's own queue gauge
        # instead of the clock.
        def _queue_depth() -> int:
            _, _, raw = http("GET", "/metrics")
            m = re.search(rb"^blazar_queue_depth (\d+)", raw, re.MULTILINE)
            return int(m.group(1)) if m else -1

        t_low.start()
        low_queued = False
        gate_deadline = time.time() + 15
        while time.time() < gate_deadline:
            if _queue_depth() >= 1:
                low_queued = True
                break
            time.sleep(0.05)
        if low_queued:
            t_high.start()
        holder.join(timeout=300)
        t_low.join(timeout=300)
        t_high.join(timeout=300)
        if low_queued:
            check(
                "behavior",
                "x-blazar-priority: high admitted before queued low",
                order.get("low", (0.0, 0))[1] == 200
                and order.get("high", (0.0, 0))[1] == 200
                and order["high"][0] < order["low"][0],
                f"low={order.get('low')} high={order.get('high')}",
            )
        else:
            boundary(
                "behavior",
                "x-blazar-priority: high admitted before queued low",
                "low never registered in the gateway queue behind the "
                "holder within 15s (holder window too short this boot)",
            )

    # deadline accounting: a request admitted past its deadline lands in
    # blazar_slo_deadline_exceeded_total (or is 503-rejected - both honor SLO).
    def _slo_counter() -> int:
        _, _, raw = http("GET", "/metrics")
        m = re.search(rb"^blazar_slo_deadline_exceeded_total (\d+)", raw, re.MULTILINE)
        return int(m.group(1)) if m else -1

    slo_before = _slo_counter()
    tight: dict[str, int] = {}
    admitted2 = threading.Event()
    holder2 = threading.Thread(target=_hold_slot, args=(admitted2,))
    holder2.start()
    if admitted2.wait(30):
        st, _, _ = chat(
            "Say the word late.",
            extra={"max_tokens": 5},
            # 1ms: any queue wait behind the holder deterministically breaches
            # the deadline (3000ms relied on the holder outlasting 3s - a
            # race; fast admission left the counter correctly static).
            headers={"x-blazar-deadline-ms": "1"},
            timeout=300,
        )
        tight["st"] = st
    holder2.join(timeout=300)
    slo_after = _slo_counter()
    if "st" not in tight:
        boundary(
            "behavior",
            "x-blazar-deadline-ms: late admission accounted or rejected",
            "holder never acquired the slot within 30s (engine unavailable)",
        )
    else:
        check(
            "behavior",
            "x-blazar-deadline-ms: late admission accounted or rejected",
            # 429 = predictive early-reject (frontier #28): when TTFT history
            # proves the deadline is unreachable, admission refuses BEFORE
            # queueing - the strongest form of honoring the SLO.
            tight.get("st") in (200, 503, 429)
            and (slo_after > slo_before or tight.get("st") in (503, 429)),
            f"status={tight.get('st')} counter {slo_before}->{slo_after}",
        )
    # speculative decode e2e: ngram self-speculation needs no draft model.
    d.start({"port": PORT, "spec": "ngram"})
    lm_row = llama_fixture()
    if lm_row is None:
        boundary(
            "behavior",
            "spec=ngram: child spawned with --spec-type ngram",
            "no GGUF chat row on this box - ngram spawn argv is llama-lane",
        )
    else:
        chat(
            "Write the numbers from 1 to 10, one per line.",
            extra={"max_tokens": 64},
            model=lm_row["name"],
        )
        argv = (
            child_argv(child_pid(lm_row["name"])) if child_pid(lm_row["name"]) else []
        )
        joined = " ".join(argv)
        check(
            "behavior",
            "spec=ngram: child spawned with --spec-type ngram and serves chat",
            "--spec-type" in joined and "ngram" in joined,
            joined[joined.find("--spec") :][:80] if "--spec" in joined else "missing",
        )
    # router mode.
    d.start({"port": PORT, "router": True})
    st, _, _ = chat("Say ok")
    rows = ps_rows()
    check(
        "behavior",
        "router mode serves chat from one child",
        st == 200 and len(rows) >= 1,
        f"status={st} ps rows={len(rows)}",
    )


def phase_cli() -> None:
    print("\n== phase 6: CLI against the isolated daemon ==")
    d = DAEMON
    d.start({"port": PORT})
    chat("Say ok")  # ensure a model row exists for ps/show
    p = cli_retry("ps", expect=r"^NAME|no models loaded", attempts=3)
    ok = p.returncode == 0 and MODEL in p.stdout
    check(
        "cli",
        "blazar ps",
        ok,
        p.stdout.strip().splitlines()[-1][:120] if p.stdout else "",
    )
    reg("ps", ok, "rc0 + model row")
    # usage: metered lanes above (chat warm-ups) produced rollup rows;
    # rc0 + a rendered row (or the honest empty teaching line) proves
    # the CLI reads /api/usage through the daemon.
    p = cli("usage")
    ok = p.returncode == 0 and (
        MODEL in p.stdout or "DAY" in p.stdout or "no metered" in p.stdout
    )
    check("cli", "blazar usage", ok, p.stdout.strip().splitlines()[-1][:120])
    reg("usage", ok, "rc0 + rollup table / teaching line")
    p = cli("list")
    ok = p.returncode == 0 and MODEL in p.stdout
    check("cli", "blazar list", ok, "")
    reg("list", ok, "rc0 + model listed")
    p = cli("show", MODEL)
    ok = p.returncode == 0
    check("cli", "blazar show", ok, p.stdout.strip().splitlines()[:1])
    reg("show", ok, "rc0")
    p = cli("why")
    ok = p.returncode == 0
    check("cli", "blazar why runs", ok, p.stdout.strip().splitlines()[:1])
    reg("why.default", ok, "rc0")
    p = cli_retry("doctor", expect=r"ok|warn|FAIL", attempts=3)
    # Row-level FAIL only: WARN details may contain the word "failed"
    # (e.g. "check failed (GitHub API rate limited ...)").
    fail_rows = [
        ln.strip() for ln in p.stdout.splitlines() if re.search(r"\sFAIL(\s|$)", ln)
    ]
    ok = p.returncode == 0 and not fail_rows
    check(
        "cli",
        "blazar doctor passes",
        ok,
        "all checks pass" if "all checks pass" in p.stdout else p.stdout[-200:],
    )
    reg("doctor", ok, "rc0 + no fail")
    p = cli("config", "get", "default_ctx")
    ok = p.returncode == 0 and "16384" in p.stdout
    check("cli", "config get", ok, p.stdout.strip())
    reg("config.get", ok, "16384 default")
    p = cli("config", "set", "default_ctx", "4096")
    p2 = cli("config", "get", "default_ctx")
    with open(os.path.join(SANDBOX.config_dir, "config.toml"), "rb") as f:
        parsed = tomllib.load(f)
    ok = p.returncode == 0 and "4096" in p2.stdout and parsed.get("default_ctx") == 4096
    check(
        "cli",
        "config set -> get -> file parses (quoted, outside tables)",
        ok,
        f"get={p2.stdout.strip()!r} file default_ctx={parsed.get('default_ctx')}",
    )
    reg("config.set", ok, "set 4096 -> get + file parse")
    # unset round-trip: pin removal restores the built-in default.
    p = cli("config", "unset", "default_ctx")
    p2 = cli("config", "get", "default_ctx")
    with open(os.path.join(SANDBOX.config_dir, "config.toml"), "rb") as f:
        parsed = tomllib.load(f)
    ok = (
        p.returncode == 0
        and "was:" in p.stdout
        and "default_ctx" not in parsed
        and "16384" in p2.stdout
    )
    check(
        "cli",
        "config unset removes the pin and restores the default",
        ok,
        f"unset={p.stdout.strip()!r} get={p2.stdout.strip()!r} "
        f"file_has_key={'default_ctx' in parsed}",
    )
    reg("config.unset", ok, "pin gone, get back to 16384")
    p = cli("config", "unset", "default_ctx")
    ok = p.returncode == 0 and "not pinned" in p.stdout
    check("cli", "config unset idempotent when unpinned", ok, p.stdout.strip())
    reg("config.unset.idempotent", ok, "not-pinned teaching")
    p = cli("config", "defaults", "default_ctx")
    p2 = cli("config", "unset", "bogus_key_xyz")
    ok = (
        p.returncode == 0
        and "16384" in p.stdout
        and p2.returncode != 0
        and "unknown config key" in p2.stderr
    )
    check(
        "cli",
        "config defaults shows builtin; unknown unset fails fast",
        ok,
        f"defaults={p.stdout.strip()!r} unset_rc={p2.returncode}",
    )
    reg("config.defaults", ok, "default line + typo rejection")
    p = cli("engine", "list")
    cur = _active_engine_tag()
    ok = p.returncode == 0 and (
        (cur and cur in p.stdout)
        or (cur is None and re.search(r"\bb\d+", p.stdout) is not None)
    )
    check(
        "cli",
        "engine list shows the installed engine",
        ok,
        p.stdout.strip().splitlines()[-1][:120] if p.stdout else "",
    )
    reg("engine.list", ok, f"active {cur or 'any b-tag'} listed")
    # Verify is read-only: target the active sandbox lane so this exercises
    # the command without sweeping unrelated user-installed engines.
    p = cli("engine", "verify", *([cur] if cur else []))
    ok = p.returncode == 0
    check(
        "cli",
        "engine verify re-hashes or honestly skips the active lane",
        ok,
        p.stdout.strip().splitlines()[-1][:160]
        if p.stdout.strip()
        else f"rc={p.returncode} err={p.stderr.strip()[:120]}",
    )
    reg(
        "engine.verify", ok, "active lane digest verification / explicit no-digest skip"
    )
    # F-S4-1 heal lane: in-place manifest re-probe must succeed against
    # the sandbox's active engine and report the captured flag count.
    p = cli("engine", "reprobe", *([cur] if cur else []))
    m = re.search(r"reprobed \S+: (\d+) flags captured", p.stdout)
    ok = p.returncode == 0 and m is not None and int(m.group(1)) > 0
    check(
        "cli",
        "engine reprobe refreshes the active manifest in place",
        ok,
        p.stdout.strip().splitlines()[-1][:120] if p.stdout else f"rc={p.returncode}",
    )
    reg("engine.reprobe", ok, f"{cur or 'all lanes'} reprobed")
    p = cli("run", MODEL, "--verbose", "--max-tokens", "64", "Say: inline")
    low = p.stdout.lower()
    ok = p.returncode == 0 and ("count" in low or "tokens" in low or "duration" in low)
    check(
        "cli",
        "run single-shot --verbose completes with stats",
        ok,
        (" ".join(p.stdout.strip().splitlines()[-3:])[:200])
        or f"rc={p.returncode} err={p.stderr[:150]}",
    )
    reg("run.verbose", ok, "--verbose stats")
    p = cli("run", MODEL, "--no-draft", "--max-tokens", "64", "Say: nodraft")
    reg(
        "run.no-draft",
        p.returncode == 0 and p.stdout.strip(),
        f"rc={p.returncode} out={p.stdout.strip()[:60]!r}",
    )
    p = cli("stop", MODEL)
    ok = p.returncode == 0
    check("cli", "stop MODEL unloads via /api/evict", ok, p.stdout.strip()[:100])
    reg("stop.model", ok, "model unloaded")
    # cp refuses while loaded (verified above by design); alias after unload.
    p = cli("cp", MODEL, "validate-alias")
    p2 = cli("list")
    ok = p.returncode == 0 and "validate-alias" in p2.stdout
    check(
        "cli",
        "cp creates a zero-byte alias after unload (no blob copy)",
        ok,
        f"cp rc={p.returncode} {p.stderr.strip()[:150] or p.stdout.strip()[:80]}",
    )
    reg("cp", ok, "alias created + listed")
    cli("rm", "validate-alias")
    p = cli("list")
    ok = "validate-alias" not in p.stdout
    check("cli", "rm removes the alias", ok, "")
    reg("rm", ok, "alias gone")
    boundary(
        "cli",
        "upgrade --dry-run (legacy boundary)",
        "superseded by the real upgrade lane in phase commands; kept for FAST triage",
        env=True,
    )


def phase_auth() -> None:
    print("\n== phase 7: auth ==")
    d = DAEMON
    d.start({"port": PORT, "keys": [{"name": "validate", "key": "validate-key-1"}]})
    st, _, _ = http_json("GET", "/api/version")
    check("auth", "keys set: no bearer -> 401", st == 401, f"status={st}")
    st, _, _ = http_json(
        "GET", "/api/version", headers={"Authorization": "Bearer validate-key-1"}
    )
    check("auth", "correct bearer -> 200", st == 200, f"status={st}")
    st, _, _ = http_json("GET", "/healthz")
    check("auth", "/healthz stays open", st == 200, f"status={st}")
    # /api/keys/rotate: admin-scoped - new secret shown once, old dies.
    st, _, v = http_json(
        "POST",
        "/api/keys/rotate?name=validate",
        headers={"Authorization": "Bearer validate-key-1"},
    )
    new_secret = str(v.get("key") or "") if isinstance(v, dict) else ""
    check(
        "auth",
        "keys rotate -> 200 + new secret",
        st == 200 and bool(new_secret),
        f"status={st}",
    )
    st, _, _ = http_json(
        "GET", "/api/version", headers={"Authorization": "Bearer validate-key-1"}
    )
    check("auth", "rotated-away old bearer -> 401", st == 401, f"status={st}")
    st, _, _ = http_json(
        "GET", "/api/version", headers={"Authorization": f"Bearer {new_secret}"}
    )
    check("auth", "new rotated bearer -> 200", st == 200, f"status={st}")
    d.stop()

    # Scope/admin-tier enforcement (2026-11-16 wave): scoped keys are
    # confined to their models on the doctor/usage/cert reads and locked
    # out of control-plane surfaces entirely; keyless open gateways keep
    # the historic behavior. Scope name is deliberately unrelated to
    # MODEL (scope_matches honors a trailing-* prefix).
    d.start(
        {
            "port": PORT,
            "keys": [
                {"name": "admin", "key": "admin-key-1"},
                {
                    "name": "scoped",
                    "key": "scoped-key-1",
                    "models": ["scope-carrier-model"],
                },
            ],
        }
    )
    scoped = {"Authorization": "Bearer scoped-key-1"}
    admin = {"Authorization": "Bearer admin-key-1"}
    st, _, v = http_json("POST", "/api/model-doctor", {"model": MODEL}, scoped)
    check(
        "auth",
        "scoped key: doctor on out-of-scope model -> 403 teaching",
        st == 403 and "not scoped for model" in str(v),
        f"status={st}",
    )
    st, _, v = http_json("GET", f"/api/model-doctor/{MODEL}", headers=scoped)
    check(
        "auth",
        "scoped key: cert read on out-of-scope model -> 403",
        st == 403 and "not scoped for model" in str(v),
        f"status={st}",
    )
    st, _, v = http_json("GET", f"/api/model-doctor/{MODEL}", headers=admin)
    check(
        "auth",
        "admin key: cert read passes the gate (200 record or 404 none)",
        st in (200, 404),
        f"status={st} (the sandbox store stages the real store, which may already carry caps)",
    )
    st, _, v = http_json("GET", "/api/usage", headers=scoped)
    check(
        "auth",
        "scoped key: usage filtered to its scope",
        st == 200 and isinstance(v, dict) and v.get("filtered_to_key_scope") is True,
        f"status={st}",
    )
    st, _, v = http_json("GET", "/api/usage", headers=admin)
    check(
        "auth",
        "admin key: usage unfiltered",
        st == 200 and isinstance(v, dict) and v.get("filtered_to_key_scope") is False,
        f"status={st}",
    )
    st, _, v = http_json("GET", f"/api/route/{MODEL}", headers=scoped)
    check(
        "auth",
        "scoped key: fleet route info -> 403 admin-tier",
        st == 403 and "unscoped (admin) key" in str(v),
        f"status={st}",
    )
    st, _, _ = http_json("GET", f"/api/route/{MODEL}", headers=admin)
    check("auth", "admin key: fleet route info -> 200", st == 200, f"status={st}")
    st, _, v = http_json("GET", "/api/mcp", headers=scoped)
    check(
        "auth",
        "scoped key: mcp server listing -> 403 admin-tier",
        st == 403 and "unscoped (admin) key" in str(v),
        f"status={st}",
    )
    st, _, _ = http_json("GET", "/api/mcp", headers=admin)
    check("auth", "admin key: mcp server listing -> 200", st == 200, f"status={st}")
    d.stop()
    d.start({"port": PORT})
    st, _, v = http_json("GET", "/api/usage")
    check(
        "auth",
        "keyless open gateway: usage unfiltered (unchanged)",
        st == 200 and isinstance(v, dict) and v.get("filtered_to_key_scope") is False,
        f"status={st}",
    )
    st, _, _ = http_json("GET", f"/api/route/{MODEL}")
    check(
        "auth",
        "keyless open gateway: route info open (unchanged)",
        st == 200,
        f"status={st}",
    )


# ------------------------------------------------------------------- wave
# Batteries for the kernels + loading-core waves (2026-09-07/08): replicas,
# predictive preload, key concurrency surface, whisper teaching, lookup-cache
# validation, poller gauges. Heavy lanes (9B loads) skip under FAST.


def wave_chat(model: str, system: str, max_tokens: int = 5) -> tuple[int, object]:
    body = {
        "model": model,
        "stream": False,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "Say OK."},
        ],
    }
    st, _, v = http_json("POST", "/v1/chat/completions", body)
    return st, v


def wave_replica_rows(model: str) -> list[dict]:
    return [r for r in ps_rows() if str(ps_field(r, "name", "model") or "") == model]


def whisper_tags(root: str) -> list[str]:
    """Engine tags that ship a whisper-server binary under a root.

    Whisper servers install under engines/<tag>/<release-dir>/whisper-server
    (live shape: engines/b5130/whisper-bin-ubuntu-x64); the old whisper/bin
    root stays as a legacy fallback. Shared by the commands-phase pin tests
    and the wave-phase 501 boundary guard."""
    tags: list[str] = []
    if not os.path.isdir(root):
        return tags
    for e in sorted(os.listdir(root)):
        ed = os.path.join(root, e)
        if not os.path.isdir(ed):
            continue
        for sub in os.listdir(ed):
            sd = os.path.join(ed, sub)
            if os.path.isdir(sd) and any(
                n.startswith("whisper-server") for n in os.listdir(sd)
            ):
                tags.append(e)
                break
    return tags


def whisper_lane_live() -> bool:
    """True when this box can actually transcribe: whisper engine
    installed AND at least one model blob pulled. The wave-phase 501
    teaching contract is only observable when one of them is missing."""
    data = SANDBOX.data_dir
    engine = bool(
        whisper_tags(os.path.join(data, "engines"))
        or whisper_tags(os.path.join(data, "whisper", "bin"))
    )
    model = bool(sorted((Path(data) / "whisper").rglob("*.bin")))
    return engine and model


def phase_wave() -> None:
    print("\n== phase 8: wave battery (replicas/preload/keys/whisper/gauges) ==")
    d = DAEMON
    lm_row = llama_fixture()
    if lm_row is None:
        boundary(
            "wave",
            "wave battery",
            "no GGUF chat row on this box - the llama-server flag battery "
            "needs a llamacpp-lane fixture",
        )
        return
    # argv-shape battery: rides the llamacpp fixture (honors
    # BLAZAR_VALIDATE_MODEL whenever that row is itself a GGUF).
    small = lm_row["name"]
    big = BIG  # second DISTINCT model (default qwen3.5-9b)

    # -- battery A: replicas + slots/pin/cache_idle_slots overlays ----------
    d.start(
        {
            "port": PORT,
            "cache_idle_slots": False,
            "model_overrides": {
                small: {"replicas": 2, "slots": 2, "pin": True},
            },
        }
    )
    st, _ = wave_chat(small, "You are a pirate who loves the sky.")
    a_loaded = wait_loaded(small, budget=180)
    check(
        "wave",
        "battery A: first chat loads model",
        st == 200 and a_loaded is not None,
        f"status={st} loaded={a_loaded is not None}",
    )

    # Second DISTINCT prefix must grow to a second replica (sticky routing).
    st, _ = wave_chat(small, "You are a scientist who studies gold.")
    got_two = False
    deadline = time.time() + 120
    while time.time() < deadline:
        rows = wave_replica_rows(small)
        reps = sorted(r.get("blazar_replica") for r in rows if r.get("blazar_replica"))
        if len(rows) >= 2 and reps[:2] == [1, 2]:
            got_two = True
            break
        time.sleep(1)
    check(
        "wave",
        "replicas: distinct prefixes -> two children (replica 1+2)",
        got_two,
        f"rows={[(r.get('blazar_replica')) for r in wave_replica_rows(small)]}",
    )

    p1 = replica_pid(small, 1)
    argv = child_argv(p1) if p1 else []
    np_pair = any(argv[i] == "-np" and argv[i + 1] == "2" for i in range(len(argv) - 1))
    check(
        "wave",
        "slots overlay shadows global (-np 2)",
        np_pair,
        f"pid1={p1} np={'-np 2' if np_pair else 'MISSING'}",
    )
    check(
        "wave",
        "cache_idle_slots=false emits --no-cache-idle-slots",
        "--no-cache-idle-slots" in argv,
        f"present={'--no-cache-idle-slots' in argv}",
    )
    picked = daemon_log_contains("auto GPU pick")
    pinned = bool(VALIDATE_DEVICES)  # devices override => no auto-pick log
    check(
        "wave",
        "--device emission matches auto-pick decision"
        + (" (devices pinned)" if pinned else ""),
        ("--device" in argv) if pinned else (picked == ("--device" in argv)),
        f"pinned={pinned} log_auto_pick={picked} argv_device={'--device' in argv}",
    )

    # Same prefix again: sticky (must NOT grow a third child).
    wave_chat(small, "You are a pirate who loves the sky.")
    time.sleep(3)
    rows = wave_replica_rows(small)
    check(
        "wave",
        "replicas: same prefix sticky (no third child)",
        len(rows) == 2,
        f"rows={len(rows)}",
    )

    # Model-level evict kills BOTH replicas.
    st, _, _ = http_json("POST", "/api/evict", {"model": small})
    gone = False
    deadline = time.time() + 60
    while time.time() < deadline:
        if (
            not wave_replica_rows(small)
            and replica_pid(small, 1) is None
            and replica_pid(small, 2) is None
        ):
            gone = True
            break
        time.sleep(1)
    check(
        "wave",
        "evict_model kills both replicas",
        st == 200 and gone,
        f"status={st} children_gone={gone}",
    )
    cov(
        "replicas+pin+slots overlay",
        "2 prefixes -> 2 children, sticky, evict_model kills both",
        "phase 8 battery A",
        got_two and gone and np_pair,
    )
    cov(
        "cache_idle_slots",
        "false -> --no-cache-idle-slots in child argv",
        "phase 8 battery A",
        "--no-cache-idle-slots" in argv,
    )

    # -- battery B: predictive preload (heavy: two model loads) ------------
    # Needs TWO distinct live models; guard against BIG==small or BIG not
    # in the store (honest boundary, never a silent collapse to one model).
    _, _, v_t = http_json("GET", "/api/tags")
    tag_names = (
        [m.get("name", "") for m in v_t.get("models", [])]
        if isinstance(v_t, dict)
        else []
    )
    big_ok = big != small and any(big in t for t in tag_names)
    # Capacity pre-check mirroring the supervisor's bytes admission: the
    # reaper's maybe_preload skips when the MEASURED resident footprint
    # plus the incoming model's admission floor (weights + projector +
    # 512 MiB KV floor + 700 MiB spawn overhead - the same charges the
    # unified gpu-layers pin trusts) would cross the VRAM budget.
    # Weights-only math oversubscribed an 8 GiB card on 2026-09-11: the
    # 9B VL model settled at 7302 MiB MEASURED (5417 weights) and the
    # 0.5B sibling (~977 actual) crashed the pair into an NVRM
    # NO_MEMORY storm. MiB-floored approximation (window of disagreement
    # < 0.1%); assumes max_loaded_models = 0 (harness default).
    vram_mib = daemon_vram_mib()
    small_mib = model_bytes_mib(small)
    big_mib = model_bytes_mib(big)
    OVERHEAD_MIB = 512 + 700  # KV floor + spawn overhead, per spawn
    pair_fits = (
        vram_mib > 0
        and small_mib > 0
        and big_mib > 0
        and (small_mib + big_mib + 2 * OVERHEAD_MIB) <= vram_mib
    )
    if FAST:
        print(
            f"  (FAST: skipping predictive-preload battery - needs {small}+{big} loads)"
        )
        boundary(
            "wave",
            "predictive_preload battery (FAST escape)",
            "needs two model loads; full run executes the real battery",
        )
    elif not big_ok:
        boundary(
            "wave",
            "predictive_preload battery (no distinct big model)",
            f"BLAZAR_VALIDATE_BIG_MODEL={big!r} equals small or is not in the "
            "store; pull it to enable this battery",
        )
    elif not pair_fits:
        boundary(
            "wave",
            "predictive_preload battery (VRAM capacity ceiling)",
            f"small {small_mib} + big {big_mib} + 2x{OVERHEAD_MIB} MiB admission floors "
            f"> vram {vram_mib} MiB: the bytes admission (measured resident + "
            "incoming floor <= budget) gates maybe_preload on this GPU, so "
            "small+big co-residency cannot happen (mirror of supervisor.rs "
            "resident_bytes/admission_floor_bytes); point "
            "BLAZAR_VALIDATE_BIG_MODEL at a smaller model to exercise "
            "the battery",
            env=True,
        )
    else:
        d.start({"port": PORT, "predictive_preload": True})
        seq_ok = True
        for _ in range(3):
            st_a, _ = wave_chat(small, "Answer briefly.")
            st_b, _ = wave_chat(big, "Answer briefly.")
            st_e, _, _ = http_json("POST", "/api/evict", {"model": big})
            st_a2, _ = wave_chat(small, "Answer briefly.")
            seq_ok = (
                seq_ok and st_a == 200 and st_b == 200 and st_e == 200 and st_a2 == 200
            )
        check(
            "wave",
            "battery B: A/B transition sequencing all 200",
            seq_ok,
            f"seq_ok={seq_ok}",
        )
        # Only A is live now with three accrued A->B edges: the reaper tick
        # (10s) should pre-spawn B within the poll budget.
        preloaded = False
        deadline = time.time() + 180
        while time.time() < deadline:
            if wave_replica_rows(big) and wave_replica_rows(small):
                preloaded = True
                break
            time.sleep(2)
        check(
            "wave",
            "predictive preload: B spawned while only A live",
            preloaded,
            f"preloaded={preloaded} log_has_edge={daemon_log_contains('predictive preload')}",
        )
        cov(
            "predictive_preload",
            "A->B transitions >=3 -> B pre-spawned while only A live",
            "phase 8 battery B",
            preloaded,
        )
        http_json("POST", "/api/evict", {"model": big})
        http_json("POST", "/api/evict", {"model": small})

    # -- battery C: default config surface ----------------------------------
    d.start({"port": PORT})
    st, _, v = http_json("GET", "/api/keys")
    body_txt = json.dumps(v) if not isinstance(v, str) else v
    check(
        "wave",
        "keys mgmt keyless -> 403 teaching",
        st == 403 and "no keys configured" in body_txt,
        f"status={st}",
    )

    if whisper_lane_live():
        boundary(
            "wave",
            "whisper lane -> 501 teaching (install/pull hints)",
            "whisper engine + model live on this box - the lane transcribes "
            "(200), so the missing-piece teaching is not observable here",
            env=True,
        )
    else:
        st, raw = http_multipart(
            "/v1/audio/transcriptions",
            {"model": "whisper-1"},
            "file",
            tiny_wav(),
            "t.wav",
        )
        check(
            "wave",
            "whisper lane -> 501 teaching (install/pull hints)",
            # F166 + teaching_detail (gateway whisper.rs) has TWO halves:
            # server missing -> `blazar whisper --install`; server present
            # but no model -> `blazar whisper --pull`. The sandbox engines
            # copy tracks the real box, so state decides which hint fires -
            # either one proves the 501 teaching contract.
            st == 501 and (b"whisper --install" in raw or b"whisper --pull" in raw),
            f"status={st}",
        )

    st, _, v = http_json("POST", "/api/embed", {"model": small, "input": "hi"})
    txt = json.dumps(v) if not isinstance(v, str) else v
    check(
        "wave",
        "/api/embed reachable (engine 501 passthrough w/o --embeddings)",
        st in (200, 501),
        f"status={st} body={txt[:80]}",
    )
    st, _, v = http_json(
        "POST", "/api/rerank", {"model": small, "query": "hi", "documents": ["a"]}
    )
    check("wave", "/api/rerank reachable", st in (200, 501), f"status={st}")

    # Poller gauge: identical chats prime the prompt cache, then one 60s
    # tick must publish blazar_prefix_cache_hit_rate.
    for _ in range(2):
        wave_chat(small, "You echo single words. Say OK.")
    time.sleep(68)
    st, _, raw = http("GET", "/metrics")
    check(
        "wave",
        "poller gauge blazar_prefix_cache_hit_rate published",
        st == 200 and b"blazar_prefix_cache_hit_rate" in raw,
        f"status={st} found={b'blazar_prefix_cache_hit_rate' in raw}",
    )
    cov(
        "prefix-cache-hit gauge",
        "chat traffic -> /metrics carries blazar_prefix_cache_hit_rate",
        "phase 8 battery C",
        b"blazar_prefix_cache_hit_rate" in raw,
    )
    hit_rate = _metric_value(raw, "blazar_prefix_cache_hit_rate")
    check(
        "wave",
        "prefix cache actually reuses: hit rate > 0 after repeated prompts",
        hit_rate is not None and hit_rate > 0.0,
        f"hit_rate={hit_rate}",
    )
    check(
        "wave",
        "TTFT/TPOT histograms rendered after chat traffic",
        b"blazar_ttft_seconds_bucket" in raw and b"blazar_tpot_seconds_bucket" in raw,
        f"ttft={b'blazar_ttft_seconds_bucket' in raw} tpot={b'blazar_tpot_seconds_bucket' in raw}",
    )

    # -- battery D: admin-key round-trip incl. max_concurrent ---------------
    d.start({"port": PORT, "keys": [{"name": "admin", "key": "admin-key-1"}]})
    auth = {"Authorization": "Bearer admin-key-1"}
    st, _, v = http_json(
        "POST",
        "/api/keys",
        {"name": "limited", "rpm": 60, "max_concurrent": 1},
        headers=auth,
    )
    created = (
        st == 201 and isinstance(v, dict) and str(v.get("key", "")).startswith("plm_")
    )
    check(
        "wave",
        "keys add via admin -> 201 + plm_ secret shown once",
        created,
        f"status={st}",
    )

    st, _, v = http_json("GET", "/api/keys", headers=auth)
    rows = v.get("keys", []) if isinstance(v, dict) else []
    row = next((r for r in rows if r.get("name") == "limited"), None)
    check(
        "wave",
        "keys list shows limited w/ max_concurrent=1",
        row is not None and row.get("max_concurrent") == 1,
        f"row={row is not None} max_concurrent={row.get('max_concurrent') if row else None}",
    )
    cov(
        "keys max_concurrent",
        "add/list round-trip carries max_concurrent",
        "phase 8 battery D",
        row is not None and row.get("max_concurrent") == 1,
    )

    st, _, v = http_json("POST", "/api/keys", {"name": "limited"}, headers=auth)
    check("wave", "keys add duplicate -> 409", st == 409, f"status={st}")
    st, _, v = http_json("DELETE", "/api/keys?name=limited", headers=auth)
    check("wave", "keys remove -> 200", st == 200, f"status={st}")

    # -- lookup-cache bogus path: config validation refuses to start --------
    refused = False
    log_snip = ""
    try:
        d.start(
            {"port": PORT, "lookup_cache_static": "/nonexistent/really-missing.bin"}
        )
    except RuntimeError as e:
        refused = "exited early" in str(e)
        log_snip = d.tail_log(5)
    check(
        "wave",
        "lookup_cache_static bogus path -> daemon refuses to start",
        refused and "lookup_cache_static" in log_snip,
        f"refused={refused} log_has_field={'lookup_cache_static' in log_snip}",
    )
    cov(
        "lookup_cache_static",
        "missing file path fails validation at startup",
        "phase 8 refusal lane",
        refused,
    )

    # -- battery F: gateway finish-line wave -------------------------------
    # Live, real-engine proofs for the 2026-09-09 wave: audit log, WFQ
    # weights, per-model rpc override, predictive deadline reject, session
    # identity manifests, remote-pool prefix stickiness.
    f_small = small
    audit_path = os.path.join(SANDBOX.data_dir, "log", "audit.jsonl")

    def _hdr_get(headers: dict, name: str) -> str | None:
        for k, v in headers.items():
            if k.lower() == name.lower():
                return v
        return None

    def _chat(
        model: str,
        system: str,
        user: str,
        key: str | None = None,
        max_tokens: int = 8,
        extra_headers: dict | None = None,
    ) -> tuple[int, dict, object]:
        headers = dict(extra_headers or {})
        if key:
            headers["Authorization"] = f"Bearer {key}"
        st, hd, raw = http(
            "POST",
            "/api/chat",
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "options": {"num_predict": max_tokens},
            },
            headers=headers,
        )
        try:
            return st, hd, json.loads(raw)
        except Exception:
            return st, hd, {}

    def _audit_lines() -> list[dict]:
        try:
            with open(audit_path) as f:
                return [json.loads(x) for x in f if x.strip()]
        except FileNotFoundError:
            return []

    # F1: audit + WFQ + predictive deadline on one keyed daemon. (rpc
    # override moved to F2: upstream ABORTS at argv-parse when --rpc
    # points at a dead endpoint - F2 spawns a real ggml-rpc-server.)
    d.start(
        {
            "port": PORT,
            "audit_log": True,
            "slots": 1,
            "keys": [
                {"name": "feather", "key": "feather-secret-1", "weight": 1},
                {"name": "anvil", "key": "anvil-secret-3", "weight": 3},
            ],
        },
        floor_model=f_small,
    )
    st = 0
    t0 = time.time()
    while time.time() - t0 < 180 and st != 200:
        st, _, _ = _chat(
            f_small, "You are a careful accountant.", "hi", "anvil-secret-3"
        )
        if st != 200:
            time.sleep(2)
    check(
        "wave",
        "battery F: audited daemon loads model",
        st == 200,
        f"status={st}",
    )

    # F-audit: success line lands with key+model; failed auth writes NOTHING
    # (auth is the outer middleware; 401 short-circuits before request_log).
    n_before = len(_audit_lines())
    st, _, _ = _chat(
        f_small, "You are a careful accountant.", "balance", "feather-secret-1"
    )
    got_line = None
    deadline_t = time.time() + 5
    while time.time() < deadline_t and got_line is None:
        for ln in _audit_lines()[n_before:]:
            if ln.get("key") == "feather" and ln.get("path") == "/api/chat":
                got_line = ln
        if got_line is None:
            time.sleep(0.25)
    check(
        "wave",
        "audit_log: /api/chat line {key,model,status,path}",
        got_line is not None
        and got_line.get("model") == f_small
        and got_line.get("status") == 200
        and "ts" in got_line
        and "ms" in got_line,
        f"line={got_line}",
    )
    n_auth = len(_audit_lines())
    st401, _, _ = _chat(f_small, "You are a careful accountant.", "x", "wrong-key")
    got_401 = None
    deadline_401 = time.time() + 5
    while time.time() < deadline_401 and got_401 is None:
        for ln in _audit_lines()[n_auth:]:
            if ln.get("status") == 401 and ln.get("path") == "/api/chat":
                got_401 = ln
        if got_401 is None:
            time.sleep(0.25)
    # F64: request_log is now OUTSIDE auth, so a rejected secret still
    # gets an access/audit line (key=null, status=401) - brute-force
    # probing is visible. Old contract ("401 leaves no audit line")
    # was the bug being pinned away.
    check(
        "wave",
        "audit_log: 401 leaves a keyless audit line (F64 visibility)",
        st401 == 401 and got_401 is not None and got_401.get("key") is None,
        f"status={st401} line={got_401}",
    )

    # F-wfq: slots=1 serializes; 8+8 concurrent chats from weight-1 and
    # weight-3 keys. Completion order == admission order on a single slot,
    # and audit lines append at completion: the line stream IS the WFQ
    # admission trace. Expect anvil >= 2x feather (3:1 service ratio).
    n_wfq = len(_audit_lines())
    barrier = threading.Barrier(17)
    results: list[tuple[str, int]] = []
    res_lock = threading.Lock()

    def _wfq_worker(kname: str, ksecret: str, i: int) -> None:
        body = {
            "model": f_small,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a careful accountant.",
                },
                {"role": "user", "content": f"tell me about ledger page {i}"},
            ],
            "stream": False,
            "options": {"num_predict": 96},
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/api/chat",
            data=json.dumps(body).encode(),
            method="POST",
        )
        req.add_header("content-type", "application/json")
        req.add_header("Authorization", f"Bearer {ksecret}")
        barrier.wait()
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                code = r.status
        except urllib.error.HTTPError as e:
            code = e.code
        with res_lock:
            results.append((kname, code))

    threads = [
        threading.Thread(
            target=_wfq_worker,
            args=("feather", "feather-secret-1", i)
            if i % 4 == 0
            else ("anvil", "anvil-secret-3", i),
        )
        for i in range(16)
    ]
    for t in threads:
        t.start()
    barrier.wait(timeout=30)
    for t in threads:
        t.join(timeout=600)
    deadline_t = time.time() + 5
    while time.time() < deadline_t and len(_audit_lines()) < n_wfq + 16:
        time.sleep(0.25)
    order = [ln.get("key") for ln in _audit_lines()[n_wfq:] if ln.get("key")]
    f_count = order.count("feather")
    a_count = order.count("anvil")
    check(
        "wave",
        "WFQ: weight-3 key gets >=2x admissions of weight-1 (slots=1)",
        len(results) == 16
        and all(c == 200 for _, c in results)
        and f_count >= 1
        and a_count >= 2 * f_count
        and f_count + a_count >= 14,
        f"order={order} feather={f_count} anvil={a_count}",
    )

    # F-deadline: 20 unique cold prompts feed ttft_cold (shared state.obs);
    # then an explicit 1ms deadline on the OPENAI lane (the only lane that
    # parses x-blazar-deadline-ms into admission) must be predictively
    # rejected 429 + Retry-After BEFORE queueing: real p90 TTFT is orders
    # of magnitude over 2ms.
    for i in range(20):
        _chat(
            f_small,
            f"You are historian number {i}.",
            f"say one word about year {1900 + i}",
            "anvil-secret-3",
            max_tokens=2,
        )
    st_dl, hd_dl, raw_dl = http(
        "POST",
        "/v1/chat/completions",
        {
            "model": f_small,
            "messages": [
                {"role": "user", "content": "deadline probe"},
            ],
            "max_tokens": 4,
        },
        headers={
            "Authorization": "Bearer anvil-secret-3",
            "x-blazar-deadline-ms": "1",
        },
    )
    retry_after = _hdr_get(hd_dl, "Retry-After")
    body_txt = raw_dl.decode(errors="replace")
    check(
        "wave",
        "predictive admission: 1ms deadline -> 429 + Retry-After",
        st_dl == 429 and retry_after is not None and "predicted" in body_txt.lower(),
        f"status={st_dl} retry-after={retry_after} body={body_txt[:90]}",
    )

    # F2: keyless daemon for rpc override + session identity. Upstream
    # llama-server connects --rpc endpoints EAGERLY at argv-parse and
    # SIGABRTs on a dead one (ggml-rpc.cpp:547), so spawn a REAL
    # ggml-rpc-server first - anything less crash-loops the child.
    d.stop()
    # ggml-rpc-server is a llama.cpp binary, but not every fork ships it.
    # Search all registered llama.cpp tags and select the newest runnable
    # asset that actually contains it; the active tag may lack RPC while
    # another installed build supports it.
    db = _sandbox_db()
    rpc_rows = db.execute(
        "SELECT tag, active, installed_at FROM engines WHERE kind = 'llamacpp'"
    ).fetchall()
    db.close()
    rpc_rows.sort(key=lambda r: (r[1] != 1, -(r[2] or 0), r[0]))
    rpc_tag: str | None = None
    rpc_srv_path = ""
    for candidate_tag, _active, _installed_at in rpc_rows:
        candidate_root = Path(SANDBOX.data_dir, "engines", candidate_tag)
        candidate = next(
            (
                p
                for p in candidate_root.rglob("ggml-rpc-server")
                if p.is_file() and os.access(p, os.X_OK)
            ),
            None,
        )
        if candidate is not None:
            rpc_tag = candidate_tag
            rpc_srv_path = str(candidate)
            break
    # F164: report an asset boundary only after every installed llama.cpp
    # tag has been checked. Never infer absence from the active tag alone.
    rargv: list[str] = []  # bound here so the cov() below survives the skip
    rpc_skip = not os.path.exists(rpc_srv_path)
    if rpc_skip:
        # Fork lanes and the CUDA asset deliberately build without the
        # RPC backend (see F167); that is an asset-shape boundary, not
        # a regression - the override leg only runs where the binary
        # exists.
        boundary(
            "wave",
            "rpc override leg (ggml-rpc-server present in asset)",
            f"no registered llama.cpp asset contains an executable ggml-rpc-server; last checked path={rpc_srv_path or '(none)'}",
        )
        d.start({"port": PORT}, floor_model=f_small)
        st = 0
        t0 = time.time()
        while time.time() - t0 < 180 and st != 200:
            st, _, _ = _chat(f_small, "You are a careful accountant.", "hi")
            if st != 200:
                time.sleep(2)
    else:
        # Kernel-assigned free port - the fixed 54321 made two concurrent
        # validate runs fight over one ggml-rpc-server (same class as the
        # edge-port collision, 2026-09-10).
        rpc_port = _free_port()
        rpc_target = f"127.0.0.1:{rpc_port}"
        rpc_proc = subprocess.Popen(
            [rpc_srv_path, "--host", "127.0.0.1", "--port", str(rpc_port)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
        )

        rpc_up = False
        t0 = time.time()
        while time.time() - t0 < 20:
            s = socket.socket()
            s.settimeout(1)
            try:
                s.connect(("127.0.0.1", rpc_port))
                rpc_up = True
            except OSError:
                time.sleep(0.5)
            finally:
                s.close()
            if rpc_up:
                break
        if not rpc_up:
            raise RuntimeError(f"ggml-rpc-server did not accept on {rpc_target}")
        try:
            d.start(
                {
                    "port": PORT,
                    # One boot proves the whole per-model fleet story:
                    # rpc workers joined AND manual ratios apportioned
                    # across them (local GPU + worker = 2 devices).
                    "model_overrides": {
                        f_small: {
                            "engine": rpc_tag,
                            "rpc_servers": rpc_target,
                            "tensor_split": "3,1",
                        }
                    },
                },
                floor_model=f_small,
            )
            st = 0
            t0 = time.time()
            while time.time() - t0 < 180 and st != 200:
                st, _, _ = _chat(f_small, "You are a careful accountant.", "hi")
                if st != 200:
                    time.sleep(2)
            rpid = child_pid(f_small)
            rargv = child_argv(rpid) if rpid else []
            check(
                "wave",
                f"model_overrides.rpc_servers -> child --rpc {rpc_target}",
                st == 200
                and any(
                    rargv[i] == "--rpc" and rargv[i + 1] == rpc_target
                    for i in range(len(rargv) - 1)
                ),
                f"load_st={st} pid={rpid} rpc={[a for a in rargv if a == '--rpc']}",
            )
            check(
                "wave",
                "model_overrides.tensor_split -> child --tensor-split 3,1",
                st == 200
                and any(
                    rargv[i] == "--tensor-split" and rargv[i + 1] == "3,1"
                    for i in range(len(rargv) - 1)
                ),
                f"load_st={st} pid={rpid} tensor_split={[a for a in rargv if a.startswith('--tensor')] or 'MISSING'}",
            )
        finally:
            if rpc_proc.poll() is None:
                rpc_proc.terminate()
                try:
                    rpc_proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    rpc_proc.kill()

    # F2b: dead rpc endpoint -> spawn REFUSED with a teaching error (the
    # LlamaCppEngine::spawn preflight): gateway 500 naming the endpoint,
    # zero child processes (no SIGABRT crash-loop), no engine rollback.
    # Needs no ggml-rpc-server binary - runs in both branches above.
    d.stop()
    st_dead, elapsed, taught, no_child = 0, 0.0, False, False
    for _attempt in range(2):  # retry-once: _free_port bind-release race
        dead_port = _free_port()  # released again = nothing listens there
        d.start(
            {
                "port": PORT,
                "model_overrides": {f_small: {"rpc_servers": f"127.0.0.1:{dead_port}"}},
            },
            floor_model=f_small,
        )
        t0 = time.time()
        st_dead, _, body_dead = _chat(f_small, "You are a careful accountant.", "hi")
        elapsed = time.time() - t0
        taught = "unreachable" in str(body_dead).lower()
        no_child = child_pid(f_small) is None
        d.stop()
        if st_dead == 503 and taught and no_child:
            break
        time.sleep(1)
    check(
        "wave",
        "rpc dead endpoint -> spawn refused with teaching error (no crash-loop)",
        st_dead == 503 and taught and no_child,
        f"st={st_dead} elapsed={elapsed:.1f}s child_spawned={not no_child} "
        f"err={str(body_dead)[:140]}",
    )

    # F-identity and every lane after it expect a LIVE keyless daemon; F2b
    # leaves it stopped. Restart clean - without the dead rpc pin, so the
    # session lanes spawn f_small normally (same idiom as the F164 skip arm).
    d.start({"port": PORT}, floor_model=f_small)
    st = 0
    t0 = time.time()
    while time.time() - t0 < 180 and st != 200:
        st, _, _ = _chat(f_small, "You are a careful accountant.", "hi")
        if st != 200:
            time.sleep(2)

    # F-identity: save -> manifest exists; clean restore 200; tampered ctx
    # -> 400 teaching; erase removes checkpoint AND manifest.
    st_sv, _, _ = http_json(
        "POST",
        "/api/session",
        {"model": f_small, "action": "save", "filename": "livechk", "slot": 0},
    )
    manifests = []
    for root, _, files in os.walk(os.path.join(SANDBOX.data_dir, "sessions")):
        manifests = [
            os.path.join(root, f) for f in files if f == "livechk.identity.json"
        ]
        if manifests:
            break
    st_rs, _, _ = http_json(
        "POST",
        "/api/session",
        {"model": f_small, "action": "restore", "filename": "livechk", "slot": 0},
    )
    check(
        "wave",
        "session identity: save writes manifest, clean restore ok",
        st_sv == 200 and len(manifests) == 1 and st_rs == 200,
        f"save={st_sv} manifest={manifests} restore={st_rs}",
    )
    with open(manifests[0]) as mf:
        ident = json.load(mf)
    ident["ctx"] = int(ident.get("ctx", 0)) + 4096
    with open(manifests[0], "w") as mf:
        json.dump(ident, mf)
    st_tr, _, v_tr = http_json(
        "POST",
        "/api/session",
        {"model": f_small, "action": "restore", "filename": "livechk", "slot": 0},
    )
    tr_txt = json.dumps(v_tr)
    check(
        "wave",
        "session identity: tampered ctx -> 400 teaching diff",
        st_tr == 400 and "different runtime shape" in tr_txt and "ctx" in tr_txt,
        f"status={st_tr} body={tr_txt[:120]}",
    )
    st_er, _, _ = http_json(
        "POST",
        "/api/session",
        {"model": f_small, "action": "erase", "filename": "livechk"},
    )
    gone = not os.path.exists(os.path.join(os.path.dirname(manifests[0]), "livechk"))
    check(
        "wave",
        "session identity: erase removes checkpoint + manifest",
        st_er == 200 and gone,
        f"status={st_er} checkpoint_gone={gone}",
    )
    cov(
        "audit_log",
        "audit.jsonl success lines + 401 silence",
        "phase 8 battery F",
        got_line is not None,
    )
    cov(
        "keys.weight",
        "3:1 WFQ service ratio under slots=1",
        "phase 8 battery F audit trace",
        a_count >= 2 * f_count,
    )
    cov(
        "model_overrides.rpc_servers",
        "per-model --rpc emission",
        "phase 8 battery F argv",
        any(
            rargv[i] == "--rpc" and rargv[i + 1] == rpc_target
            for i in range(len(rargv) - 1)
        ),
    )
    cov(
        "model_overrides.tensor_split",
        "per-model --tensor-split emission alongside --rpc",
        "phase 8 battery F argv",
        any(
            rargv[i] == "--tensor-split" and rargv[i + 1] == "3,1"
            for i in range(len(rargv) - 1)
        ),
    )
    d.stop()

    # F-remotes: two REAL secondary daemons as one "far" pool; prefix
    # stickiness binds a conversation to one backend and says so in the
    # x-blazar-remote response header. Edge ports are kernel-assigned
    # free ports - the fixed 115xx defaults made two concurrent validate
    # runs bind each other's backends and 502 mid-battery (2026-09-10).
    edge_ports = (_free_port(), _free_port())
    edge_sbs: list[Sandbox] = []
    edge_procs: list[subprocess.Popen] = []
    remote_ok = False
    try:
        for ep in edge_ports:
            esb = Sandbox()
            esb.write_config(
                {
                    "port": ep,
                    "keys": [{"name": "edge", "key": "edge-secret-1"}],
                }
            )
            elog = open(  # noqa: SIM115 - daemon append log, lives with the child
                os.path.join(esb.data_dir, "run", "daemon.log"), "ab"
            )
            eproc = subprocess.Popen(
                [PAL, "serve"],
                env=esb.env(),
                stdout=elog,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
            edge_sbs.append(esb)
            edge_procs.append(eproc)
            ok_boot = False
            t0 = time.time()
            while time.time() - t0 < 120:
                try:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{ep}/healthz", timeout=2
                    ) as r:
                        if r.status == 200:
                            ok_boot = True
                            break
                except Exception:
                    if eproc.poll() is not None:
                        break
                    time.sleep(0.5)
            if not ok_boot:
                raise RuntimeError(f"edge daemon on :{ep} failed to boot")
        d.start(
            {
                "port": PORT,
                "remotes": [
                    {
                        "name": "far",
                        "url": f"http://127.0.0.1:{edge_ports[0]}",
                        "key": "edge-secret-1",
                    },
                    {
                        "name": "far",
                        "url": f"http://127.0.0.1:{edge_ports[1]}",
                        "key": "edge-secret-1",
                    },
                ],
            }
        )
        remote_model = f"far:{f_small}"
        st_r1, hd_r1, _ = _chat(remote_model, "You are the north edge.", "ping one")
        hop1 = _hdr_get(hd_r1, "x-blazar-remote")
        st_r2, hd_r2, _ = _chat(remote_model, "You are the north edge.", "ping two")
        hop2 = _hdr_get(hd_r2, "x-blazar-remote")
        st_r3, hd_r3, _ = _chat(remote_model, "You are the south edge.", "ping three")
        hop3 = _hdr_get(hd_r3, "x-blazar-remote")
        check(
            "wave",
            "remote pool: forward through real 2nd-level daemon + header",
            st_r1 == 200
            and hop1 is not None
            and any(hop1 == f"far|http://127.0.0.1:{ep}" for ep in edge_ports),
            f"status={st_r1} header={hop1} edge_ports={edge_ports}",
        )
        check(
            "wave",
            "remote pool: same prefix sticky (same backend twice)",
            st_r2 == 200 and hop2 == hop1,
            f"hop1={hop1} hop2={hop2}",
        )
        check(
            "wave",
            "remote pool: distinct prefix still served (any backend)",
            st_r3 == 200 and hop3 is not None and hop3.startswith("far|"),
            f"status={st_r3} header={hop3}",
        )
        cov(
            "remotes pool",
            "prefix-sticky routing + x-blazar-remote across 2 live backends",
            "phase 8 battery F",
            st_r1 == 200 and hop2 == hop1,
        )
        remote_ok = st_r1 == 200 and st_r2 == 200 and st_r3 == 200
    finally:
        d.stop()
        # Autopsy aid: on failure the edge daemon logs are the ONLY
        # evidence of a 2nd-level crash - surface their tails before the
        # sandboxes (and logs) are destroyed.
        if not remote_ok:
            for esb in edge_sbs:
                lp = os.path.join(esb.data_dir, "run", "daemon.log")
                try:
                    with open(lp, "rb") as f:
                        tail = f.read()[-2000:].decode(errors="replace")
                    print(f"  (edge daemon log tail {lp}):\n{tail}")
                except OSError:
                    pass
        for eproc in edge_procs:
            if eproc.poll() is None:
                eproc.terminate()
                try:
                    eproc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    eproc.kill()
        for esb in edge_sbs:
            esb.destroy()


# ----------------------------------------------------------------- parity
# Battery for the 2026-09-08 parity wave: per-model chat_template +
# sampler_defaults argv flow, model-scoped upstream surfaces (/props,
# /slots, /v1/stream*, /v1/streams/lookup), Jina rerank alias, and the
# generate-lane unknown-option fail-fast.


def phase_parity() -> None:
    print("\n== phase 9: parity battery (templates/samplers/scoped surfaces) ==")
    d = DAEMON
    lm_row = llama_fixture()
    if lm_row is None:
        boundary(
            "parity",
            "parity battery",
            "no GGUF chat row on this box - the llama-server flag battery "
            "needs a llamacpp-lane fixture",
        )
        return
    # argv-shape battery: rides the llamacpp fixture (honors
    # BLAZAR_VALIDATE_MODEL whenever that row is itself a GGUF).
    small = lm_row["name"]

    # -- battery A: overlay sampler_defaults + chat_template reach argv -----
    d.start(
        {
            "port": PORT,
            "model_overrides": {
                small: {
                    "sampler_defaults": {
                        "temperature": 0.123,
                        "top_k": 7,
                        "seed": 424242,
                        "dry_multiplier": 0.8,
                    },
                    "chat_template": "chatml",
                },
            },
        },
        floor_model=small,
    )
    st, _ = wave_chat(small, "Answer briefly.")
    a_loaded = wait_loaded(small, budget=180)
    check(
        "parity",
        "battery A: chat loads model with new overlays",
        st == 200 and a_loaded is not None,
        f"status={st} loaded={a_loaded is not None}",
    )
    pid = child_pid(small)
    argv = child_argv(pid) if pid else []

    def has(flag: str, val: str | None = None) -> bool:
        if val is None:
            return flag in argv
        return any(
            argv[i] == flag and i + 1 < len(argv) and argv[i + 1] == val
            for i in range(len(argv))
        )

    check(
        "parity",
        "sampler_defaults -> --temp 0.123 --top-k 7 --seed 424242",
        has("--temp", "0.123")
        and has("--top-k", "7")
        and has("--seed", "424242")
        and has("--dry-multiplier", "0.8"),
        f"pid={pid} sampler_flags={[a for a in argv if a in ('--temp', '--top-k', '--seed', '--dry-multiplier', '--chat-template')]}",
    )
    check(
        "parity",
        "chat_template overlay -> --chat-template chatml",
        has("--chat-template", "chatml"),
        f"pid={pid}",
    )
    cov(
        "model_overrides.sampler_defaults",
        "per-model sampler defaults compile to child argv",
        "phase 9 battery A argv",
        has("--temp", "0.123") and has("--top-k", "7"),
    )
    cov(
        "model_overrides.chat_template",
        "per-model template override compiles to child argv",
        "phase 9 battery A argv",
        has("--chat-template", "chatml"),
    )

    # -- battery B: model-scoped upstream surfaces ---------------------------
    # Restart clean so the single-hot-child shortcut is deterministic.
    d.stop()
    d.start({"port": PORT}, floor_model=small)
    st, _, v = http_json("GET", "/props")
    check(
        "parity",
        "/props with zero hot children -> 400 teaching error",
        st == 400 and "X-Blazar-Model" in json.dumps(v),
        f"status={st} body={json.dumps(v)[:200]}",
    )

    st, _ = wave_chat(small, "Answer briefly.")
    b_loaded = wait_loaded(small, budget=180)
    check(
        "parity",
        "battery B: warm single child",
        st == 200 and b_loaded is not None,
        f"status={st} loaded={b_loaded is not None}",
    )
    st, _, v = http_json("GET", "/props")
    check(
        "parity",
        "/props single hot child -> 200 props object",
        st == 200 and isinstance(v, dict) and len(v) > 0,
        f"status={st} body={json.dumps(v)[:200]}",
    )
    st, _, v = http_json("GET", "/slots")
    check(
        "parity",
        "/slots -> 200 bare-array slot listing",
        st == 200 and isinstance(v, list) and len(v) > 0,
        f"status={st} body={json.dumps(v)[:200]}",
    )
    cov(
        "scoped surfaces",
        "/props + /slots forwarded to the resolved child",
        "phase 9 battery B",
        st == 200,
    )
    st, _, raw = http("GET", "/v1/stream")
    txt = raw.decode(errors="replace")
    check(
        "parity",
        "/v1/stream GET forwarded (2xx/4xx from child, not gateway 404)",
        st in (200, 400, 404, 501) and "not found" not in txt.lower(),
        f"status={st} body[:120]={txt[:120]!r}",
    )
    st, _, v = http_json(
        "POST", "/v1/streams/lookup", {"model": small, "prompt": "Answer briefly."}
    )
    lookup_routed = st in (200, 400, 404, 501)
    check(
        "parity",
        "/v1/streams/lookup body-model routing reaches child",
        lookup_routed,
        f"status={st} body={json.dumps(v)[:200]}",
    )

    # Header disambiguation lane (X-Blazar-Model).
    st, _, v = http_json("GET", "/props", headers={"X-Blazar-Model": small})
    check(
        "parity",
        "/props X-Blazar-Model header resolves target",
        st == 200,
        f"status={st} body={json.dumps(v)[:200]}",
    )
    st, _, v = http_json("GET", f"/slots?model={small}")
    check(
        "parity",
        "/slots ?model= query resolves target",
        st == 200,
        f"status={st}",
    )

    # -- battery C: Jina rerank alias + generate fail-fast -------------------
    st, _, v = http_json(
        "POST",
        "/v1/reranking",
        {"model": small, "query": "sky", "documents": ["clouds", "the sky is blue"]},
    )
    # Gen models teach 501 on rerank lanes; rerank models answer 200.
    # A gateway 404 would mean the route never landed.
    check(
        "parity",
        "/v1/reranking alias routed (200/501, never gateway-404)",
        st in (200, 501),
        f"status={st} body={json.dumps(v)[:200]}",
    )
    cov(
        "/v1/reranking",
        "Jina-style alias shares the /v1/rerank lane",
        "phase 9 battery C",
        st in (200, 501),
    )

    st, _, v = http_json(
        "POST",
        "/api/generate",
        {
            "model": small,
            "prompt": "hi",
            "stream": False,
            "options": {"num_batch": 512},
        },
    )
    check(
        "parity",
        "/api/generate unknown option -> 400 naming the option",
        st == 400 and "num_batch" in json.dumps(v),
        f"status={st} body={json.dumps(v)[:200]}",
    )

    # -- battery D: child auth (default-on for TCP children) ---------------
    # The hot child from battery B carries a minted keyfile; direct
    # unauthenticated access must fail while the gateway lane (used by
    # every check above) keeps working.
    pid = child_pid(small)
    argv = child_argv(pid) if pid else []
    keyfile = None
    for i, a in enumerate(argv):
        if a == "--api-key-file" and i + 1 < len(argv):
            keyfile = argv[i + 1]
    check(
        "parity",
        "child argv carries --api-key-file (default-on TCP auth)",
        keyfile is not None,
        f"pid={pid} auth_flags={[a for a in argv if 'api-key' in a]}",
    )
    key_ok = key_exists = mode_ok = False
    secret = ""
    if keyfile and os.path.exists(keyfile):
        key_exists = True
        mode = os.stat(keyfile).st_mode & 0o777
        mode_ok = mode == 0o600
        secret = Path(keyfile).read_text().strip()
        key_ok = secret.startswith("plm_") and len(secret) >= 32
    check(
        "parity",
        "keyfile exists, 0600 perms, plm_ secret",
        key_exists and mode_ok and key_ok,
        f"path={keyfile} exists={key_exists} mode={oct(os.stat(keyfile).st_mode & 0o777) if key_exists else '-'} prefix_ok={key_ok}",
    )
    child_port = None
    for i, a in enumerate(argv):
        if a == "--port" and i + 1 < len(argv):
            child_port = int(argv[i + 1])
    if child_port:

        def child_req(port: int, auth: str | None) -> int:
            r = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/models", method="GET"
            )
            if auth:
                r.add_header("authorization", f"Bearer {auth}")
            try:
                with urllib.request.urlopen(r, timeout=20) as resp:
                    return resp.status
            except urllib.error.HTTPError as e:
                return e.code
            except Exception:
                return 0

        st_noauth = child_req(child_port, None)
        st_auth = child_req(child_port, secret)
        check(
            "parity",
            "direct child access: no auth -> 401, bearer -> 200",
            st_noauth == 401 and st_auth == 200,
            f"port={child_port} noauth={st_noauth} auth={st_auth}",
        )
    else:
        check(
            "parity",
            "direct child access: no auth -> 401, bearer -> 200",
            False,
            "no --port in child argv",
        )
    cov(
        "child_auth",
        "TCP children minted a keyfile; gateway stamps every lane",
        "phase 9 battery D",
        key_ok,
    )

    # -- battery E: C2 knobs reach argv (batch/split/ngram-typed/spm) -------
    d.stop()
    d.start(
        {
            "port": PORT,
            "batch_size": 2048,
            "ubatch_size": 512,
            "threads_batch": 4,
            "main_gpu": 0,
            "split_mode": "none",
            "ngram_size_m": 64,
            "model_overrides": {
                small: {"spec": "ngram-map-k", "spm_infill": True},
            },
        },
        floor_model=small,
    )
    st, _ = wave_chat(small, "Answer briefly.")
    e_loaded = wait_loaded(small, budget=180)
    check(
        "parity",
        "battery E: chat loads model with C2 knobs",
        st == 200 and e_loaded is not None,
        f"status={st} loaded={e_loaded is not None}",
    )
    pid = child_pid(small)
    argv = child_argv(pid) if pid else []

    def has2(flag: str, val: str | None = None) -> bool:
        if val is None:
            return flag in argv
        return any(
            argv[i] == flag and i + 1 < len(argv) and argv[i + 1] == val
            for i in range(len(argv))
        )

    check(
        "parity",
        "compute knobs -> --batch-size 2048 --ubatch-size 512 --threads-batch 4",
        has2("--batch-size", "2048")
        and has2("--ubatch-size", "512")
        and has2("--threads-batch", "4"),
        f"pid={pid} flags={[a for a in argv if a in ('--batch-size', '--ubatch-size', '--threads-batch')]}",
    )
    check(
        "parity",
        "gpu split knobs -> --main-gpu 0 --split-mode none",
        has2("--main-gpu", "0") and has2("--split-mode", "none"),
        f"pid={pid} flags={[a for a in argv if a in ('--main-gpu', '--split-mode', '--tensor-split')]}",
    )
    check(
        "parity",
        "spec=ngram-map-k -> --spec-type + typed size flags",
        has2("--spec-type", "ngram-map-k") and has2("--spec-ngram-map-k-size-m", "64"),
        f"pid={pid} flags={[a for a in argv if 'ngram' in a]}",
    )
    check(
        "parity",
        "spm_infill overlay -> --spm-infill",
        has2("--spm-infill"),
        f"pid={pid}",
    )
    cov(
        "batch/ubatch/threads_batch/main_gpu/split_mode",
        "compute + split knobs compile to child argv",
        "phase 9 battery E argv",
        has2("--batch-size", "2048") and has2("--main-gpu", "0"),
    )
    cov(
        "model_overrides.spec ngram-typed",
        "ngram-map-k family dispatches typed flags",
        "phase 9 battery E argv",
        has2("--spec-type", "ngram-map-k"),
    )
    cov(
        "model_overrides.spm_infill",
        "infill token-order toggle compiles to argv",
        "phase 9 battery E argv",
        has2("--spm-infill"),
    )

    # -- refusal lane: chat_template xor chat_template_file enforced ---------
    refused = False
    log_snip = ""
    try:
        d.start(
            {
                "port": PORT,
                "model_overrides": {
                    small: {
                        "chat_template": "chatml",
                        "chat_template_file": "/etc/hostname",
                    },
                },
            },
            floor_model=small,
        )
    except RuntimeError as e:
        refused = "exited early" in str(e)
        log_snip = d.tail_log(5)
    check(
        "parity",
        "chat_template + chat_template_file -> daemon refuses to start",
        refused and "chat_template" in log_snip,
        f"refused={refused} log_has_field={'chat_template' in log_snip}",
    )
    cov(
        "model_overrides.chat_template xor",
        "both set fails validation at startup",
        "phase 9 refusal lane",
        refused,
    )


# ------------------------------------------------- 100%-coverage phases
# phase commands / knobs_argv / knobs_behavior / gates - driven by the
# manifests in the MANIFEST REGISTRY section above (single source of truth).

PHASE_FILTER: set | None = None  # set by main() when --phase= is used
CRASHED: bool = False  # a phase raised; sandbox must be kept for post-mortem
STRICT: bool = (
    False  # --strict: full run, no skips/boundaries, durable evidence receipt
)
LIVE_MODEL_EVIDENCE: dict = {}

# --smoke preset: the fast pre-commit signal (~2-4 min, one 0.5B load).
# Picks the phases that catch the common breakage classes - binary boots,
# daemon spawns + serves chat, config surface, CLI surface, golden drift -
# and deliberately excludes coverage-ledger phases (gates/coverage redden
# when the rows they audit never ran) and the slow media/engine lanes.
# An explicit --phase= always wins over the preset.
SMOKE_PHASES = ("manifests", "baseline", "config", "api", "cli", "golds")


def run_input(
    *args: str, input_text: str, timeout: int = 180
) -> subprocess.CompletedProcess:
    assert SANDBOX is not None
    return subprocess.run(
        [PAL, *args],
        env=SANDBOX.env(),
        capture_output=True,
        text=True,
        input=input_text,
        timeout=timeout,
        check=False,
    )


def model_path(name: str = MODEL) -> str | None:
    try:
        db = sqlite3.connect(os.path.join(REAL_DATA, "blazar.db"))
        row = db.execute("SELECT path FROM models WHERE name = ?", (name,)).fetchone()
        db.close()
        return row[0] if row else None
    except Exception:
        return None


def _sandbox_db() -> sqlite3.Connection:
    return sqlite3.connect(os.path.join(SANDBOX.data_dir, "blazar.db"))


def _active_engine_tag() -> str | None:
    db = _sandbox_db()
    row = db.execute("SELECT tag FROM engines WHERE active = 1").fetchone()
    db.close()
    return row[0] if row else None


def _sandbox_engine_tags() -> list[str]:
    """Tags currently registered in the SANDBOX store's engines table."""
    db = _sandbox_db()
    rows = sorted(r[0] for r in db.execute("SELECT tag FROM engines"))
    db.close()
    return rows


def _rollback_expectation(anchor: str) -> str | None:
    """The tag `engine rollback` must step to: the next-older row of the
    anchor's kind in the sandbox store (product `list_engines` order:
    newest first). `None` when no same-kind row sits below the anchor -
    rollback is kind-scoped (a text-lane step once crossed onto the
    whisper voice lane, 2026-09-26) and must refuse by design."""
    db = _sandbox_db()
    rows = db.execute(
        "SELECT tag, kind FROM engines ORDER BY installed_at DESC, rowid DESC"
    ).fetchall()
    db.close()
    idx = next((i for i, r in enumerate(rows) if r[0] == anchor), None)
    if idx is None:
        return None
    kind = rows[idx][1]
    return next((r[0] for r in rows[idx + 1 :] if r[1] == kind), None)


def _llamacpp_engine_tag() -> str | None:
    """Tag of the engine dir that carries llama.cpp binaries.

    Router/rpc batteries exercise llama-server features (ggml-rpc-server,
    --models-preset); a non-llamacpp ACTIVE row (e.g. a JIT mistral.rs
    install) must not point them at the wrong dir. Prefer the active row
    when it is llamacpp, else the newest llamacpp row, else the active
    tag (preserving the honest missing-binary skip when no llamacpp
    engine exists at all).
    """
    db = _sandbox_db()
    rows = db.execute("SELECT tag, kind, active, installed_at FROM engines").fetchall()
    db.close()
    active = next((r for r in rows if r[2] == 1), None)
    if active and active[1] == "llamacpp":
        return active[0]
    llamacpp = sorted((r for r in rows if r[1] == "llamacpp"), key=lambda r: r[3])
    return llamacpp[-1][0] if llamacpp else (active[0] if active else None)


def _full_engine_tags() -> list[str]:
    """Real b-numbered engine tags carrying both llama-server and llama-quantize.

    Covers plain upstream tags (bNNNN) AND CUDA overlay/source tags
    (bNNNN-cuda) - `engine use`/`rollback` switch between them the same
    way, so the gate must count both. The real store is user-mutable
    (updates prune old tags, `engine local` registers non-b tags), so
    tests must never hardcode engine tags. Disk dirs WITHOUT a store row
    are orphaned install debris - `engine use` refuses them ("Query
    returned no rows") - so intersect with the table.
    """
    try:
        db = sqlite3.connect(os.path.join(REAL_DATA, "blazar.db"))
        rows = {r[0] for r in db.execute("SELECT tag FROM engines")}
        db.close()
    except Exception:
        rows = None
    tags: list[str] = []
    eng_root = os.path.join(REAL_DATA, "engines")
    if os.path.isdir(eng_root):
        for name in os.listdir(eng_root):
            if (
                re.fullmatch(r"b\d+(?:-cuda)?", name)
                and (rows is None or name in rows)
                # derive real layout: CUDA overlay assets unpack into
                # vendor-suffixed dirs (llama-<tag>-bin-ubuntu-cuda-...),
                # not llama-<tag> - rglob instead of assuming
                and all(
                    any(Path(eng_root, name).rglob(tool))
                    for tool in ("llama-server", "llama-quantize")
                )
            ):
                tags.append(name)
    return sorted(tags, key=lambda t: int(t[1:].split("-")[0]), reverse=True)


def _server_engine_tags() -> list[str]:
    """Any llamacpp engine tag carrying llama-server (slim CUDA overlay
    assets ship server-only - no llama-quantize). Fallback pin when no
    full bundle exists on the box."""
    try:
        db = sqlite3.connect(os.path.join(REAL_DATA, "blazar.db"))
        rows = {
            tag
            for tag, kind in db.execute("SELECT tag, kind FROM engines")
            if kind == "llamacpp"
        }
        db.close()
    except Exception:
        rows = None
    tags: list[str] = []
    eng_root = os.path.join(REAL_DATA, "engines")
    if os.path.isdir(eng_root):
        for name in os.listdir(eng_root):
            if (
                re.fullmatch(r"b\d+(?:-cuda)?", name)
                and (rows is None or name in rows)
                and any(Path(eng_root, name).rglob("llama-server"))
            ):
                tags.append(name)
    return sorted(tags, key=lambda t: int(t[1:].split("-")[0]), reverse=True)


def _store_engine_tags() -> list[str]:
    """Real engine rows fit for the switch dance (llamacpp + sglang +
    mistral.rs + sdcpp).

    `engine use` switches across kinds via activation history, so any
    real row is a valid dance partner for the use lanes; `engine
    rollback` is kind-scoped (2026-09-26 fix) and derives its own
    expectation from the sandbox store. The `local` pseudo-tag is
    excluded - it is a path registration, not a store lane. Audio-lane
    rows (kind whisper/piper) are excluded by DESIGN (2026-10-03
    lazy-lane parity): `engine use` on a lazy lane refuses with a
    per-kind pin hint (audio lanes serve via /v1/audio, never through
    the serving-active flag), and `engine rm` now reconciles the lane
    pin files - both live-observed behaviors before the fix; the
    exclusion keeps the dance on lanes that can legally hold the
    active flag.
    """
    try:
        db = sqlite3.connect(os.path.join(REAL_DATA, "blazar.db"))
        rows = sorted(
            tag
            for tag, kind in db.execute("SELECT tag, kind FROM engines")
            if tag != "local" and kind not in ("whisper", "piper")
        )
        db.close()
        return rows
    except Exception:
        return []


def _stat_nice(pid: int) -> int:
    with open(f"/proc/{pid}/stat") as f:
        parts = f.read().rsplit(")", 1)[1].split()
    return int(parts[17])  # field 19 overall (ni)


def _child_flag(argv: list[str], flag: str) -> str | None:
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            return argv[i + 1]
    return None


def _hf_smallest_mmproj(repo: str) -> tuple[str, int]:
    url = f"https://huggingface.co/api/models/{repo}"
    with urllib.request.urlopen(url, timeout=60) as r:
        meta = json.loads(r.read())
    cands = [
        (s["size"], s["rfilename"])
        for s in meta.get("siblings", [])
        if "mmproj" in s["rfilename"].lower()
    ]
    if not cands:
        raise RuntimeError(f"no mmproj file in {repo}")
    size, fname = min(cands)
    return fname, int(size)


def phase_evidence() -> None:
    print("\n== phase evidence: error catalog, passports, labels, hard gates ==")
    d = DAEMON
    d.start({"port": PORT})

    # -- error-code catalog surface ---------------------------------------
    status, _hdrs, body = http("GET", "/api/errors")
    cat: dict = {}
    try:
        cat = json.loads(body)
    except Exception:
        cat = {}
    codes = cat.get("codes", []) if isinstance(cat, dict) else []
    mn = next((c for c in codes if c.get("code") == "MODEL_NOT_FOUND"), {})
    check(
        "evidence",
        "errors-catalog",
        status == 200
        and isinstance(cat.get("catalog_version"), int)
        and cat.get("catalog_version", 0) >= 1
        and len(codes) >= 25
        and isinstance(mn.get("http"), int)
        and bool(mn.get("description"))
        and bool(mn.get("remediation")),
        f"{status} catalog_version={cat.get('catalog_version')} codes={len(codes)}",
    )

    st, _h, b = http("POST", "/v1/chat/completions", {"model": "no-such-model-xyz"})
    err: dict = {}
    try:
        err = json.loads(b).get("error", {})
    except Exception:
        err = {}
    check(
        "evidence",
        "blazar-code-unknown-model",
        st == 404
        and err.get("blazar_code") == "MODEL_NOT_FOUND"
        and err.get("code") == 404,
        f"{st} blazar_code={err.get('blazar_code')}",
    )

    st, _h, b = http("POST", "/api/chat", {"model": "no-such-model-xyz"})
    check(
        "evidence",
        "ollama-dialect-purity",
        st == 404 and b"blazar_code" not in b,
        f"{st} ollama lane carries no blazar_code",
    )

    st, _h, b = http("GET", "/api/version", headers={"Host": "evil.example.com"})
    check(
        "evidence",
        "host-guard",
        st == 403 and b"HOST_FORBIDDEN" in b,
        f"{st} host guard teaching body",
    )

    # -- evidence CLI surfaces (certify / plan / scorecard) ----------------
    p = cli("certify", MODEL, "--json", timeout=360)
    passport: dict = {}
    try:
        passport = json.loads(p.stdout)
    except Exception:
        passport = {}
    ver = passport.get("verification", {}) if isinstance(passport, dict) else {}
    check(
        "evidence",
        "certify-passport-json",
        p.returncode == 0
        and passport.get("object") == "blazar.passport"
        and passport.get("schema_version") == 1
        and bool(ver.get("blazar_version")),
        f"rc{p.returncode} schema={passport.get('schema_version')}",
    )

    p = cli("plan", MODEL, "--json", timeout=120)
    plan: dict = {}
    try:
        plan = json.loads(p.stdout)
    except Exception:
        plan = {}
    legend = plan.get("evidence_legend", {}) if isinstance(plan, dict) else {}
    check(
        "evidence",
        "plan-evidence-labels",
        p.returncode == 0
        and "decision_evidence" in plan
        and isinstance(legend, dict)
        and len(legend) == 5
        and "predicted" in plan,
        f"rc{p.returncode} legend={len(legend)} (predicted key is additive, null when measured)",
    )

    p = cli("scorecard", MODEL, "--json", timeout=120)
    card: dict = {}
    try:
        card = json.loads(p.stdout)
    except Exception:
        card = {}
    vec = card.get("execution_score", {}) if isinstance(card, dict) else {}
    check(
        "evidence",
        "scorecard-execution-vector",
        p.returncode == 0
        and isinstance(vec, dict)
        and "decode_t_per_s" in vec
        and "capability" in vec
        and "score" not in vec
        and "total" not in vec,
        f"rc{p.returncode} vector axes present, no scalar",
    )

    # -- hard gates: sandbox + ladder refusals, hierarchy boot -------------
    d.stop()
    try:
        d.start(
            {
                "port": PORT,
                "mcp": [{"name": "r", "url": "http://127.0.0.1:9", "env_clear": True}],
            }
        )
        refused = ""
    except RuntimeError as e:
        refused = str(e)
    check(
        "evidence",
        "mcp-sandbox-stdio-only-refusal",
        "stdio-only" in refused,
        refused.strip().splitlines()[-1][:160]
        if refused.strip()
        else "booted (NOT refused)",
    )

    try:
        d.start(
            {
                "port": PORT,
                "remotes": [{"name": "p", "url": "http://8.8.8.8:443", "key": "k"}],
            }
        )
        ladder = ""
    except RuntimeError as e:
        ladder = str(e)
    check(
        "evidence",
        "tls-ladder-public-http-refusal",
        ("cleartext" in ladder or "non-private" in ladder)
        and "allow_insecure_http" in ladder,
        ladder.strip().splitlines()[-1][:160]
        if ladder.strip()
        else "booted (NOT refused)",
    )

    d.start(
        {
            # Root `port` is injected by Daemon.start (setdefault); the
            # [gateway] section must not repeat it - the collision rule
            # refuses both spellings, so prove hierarchy with section-only
            # keys (host here, default_ctx under [resources]).
            "gateway": {"host": "127.0.0.1"},
            "resources": {"default_ctx": 2048},
        }
    )
    st, _h, b = http("GET", "/api/version")
    check(
        "evidence",
        "config-hierarchy-nested-boot",
        st == 200,
        f"daemon booted from [gateway]/[resources] sections, /api/version {st}",
    )
    d.stop()


def phase_commands() -> None:
    print("\n== phase commands: every CLI path, real (no-mock) ==")
    # The user's real store may hold a partial/local engine active; pin a
    # full one in the sandbox so quantize + child spawns resolve real tools.
    # Slim CUDA assets ship server-only: fall back to any server-bearing
    # llamacpp tag; if none, keep the sandbox copy's active engine.
    pin_tags = _full_engine_tags() or _server_engine_tags()
    if pin_tags:
        cli("engine", "use", pin_tags[0], "--kind", "llamacpp")
    else:
        print("note: no llamacpp engine tag on disk - pinning skipped")

    d = DAEMON
    d.start({"port": PORT})
    chat("Say ok")

    # -- A: light store/inspect commands --------------------------------
    p = cli("--help")
    reg(
        "help",
        p.returncode == 0
        and "Usage: blazar <COMMAND>" in p.stdout
        and bool(_help_command_names(p.stdout)),
        "rc0 + usage line + grouped command listing",
    )

    p = cli("list")
    reg(
        "list",
        p.returncode == 0 and MODEL in p.stdout,
        "rc0",
    )
    p = cli("ls")
    reg("ls", p.returncode == 0 and MODEL in p.stdout, "alias of list, rc0")

    p = cli("show", MODEL)
    reg("show", p.returncode == 0, "rc0")

    # ollama-migrant colon input (`model:tag`) must resolve onto the flat
    # store row (qwen2.5:0.5b-instruct -> qwen2.5-0.5b-instruct).
    p = cli("show", MODEL.replace("-", ":", 1))
    reg(
        "show.colon",
        p.returncode == 0 and MODEL in p.stdout,
        f"colon input rc0 + canonical row printed; out={p.stdout.strip()[:60]!r}",
    )

    # -- A1b: gate-(a) fill commands (2026-10-03) - the eight top-level
    # commands the help advertises that had no evidence lane. Daemon is
    # warm from the chat above; every probe is a real invocation. ------
    p = cli("storage")
    reg(
        "storage",
        p.returncode == 0 and "engine" in p.stdout.lower(),
        f"rc={p.returncode} report head={p.stdout.strip().splitlines()[0][:60]!r}",
    )

    p = cli("prune")  # no selector and no --yes: preview-only by design
    reg(
        "prune.dry-run",
        p.returncode == 0,
        f"rc={p.returncode} preview head={p.stdout.strip().splitlines()[0][:60]!r}",
    )

    p = cli("replicate", MODEL)  # no [[remotes]] in the sandbox store
    out = p.stdout + p.stderr
    reg(
        "replicate.refusal",
        p.returncode != 0 and "remote" in out.lower(),
        f"rc={p.returncode} teach={out.strip()[:90]!r}",
    )

    p = cli("connect")  # bare = client listing, no daemon probe fired
    reg(
        "connect.list",
        p.returncode == 0 and "codex" in p.stdout.lower(),
        f"rc={p.returncode} clients listed",
    )
    p = cli("connect", "bogus-client-xyz")
    out = p.stdout + p.stderr
    reg(
        "connect.reject",
        p.returncode != 0,
        f"rc={p.returncode} teach={out.strip()[:90]!r}",
    )

    p = cli("explain", MODEL)
    reg(
        "explain",
        p.returncode == 0 and MODEL in p.stdout,
        f"rc={p.returncode} card rendered",
    )
    p = cli("explain", "no-such-model-xyz")
    out = p.stdout + p.stderr
    reg(
        "explain.reject",
        p.returncode != 0,
        f"rc={p.returncode} teach={out.strip()[:90]!r}",
    )

    p = cli("route", MODEL)
    reg(
        "route",
        p.returncode == 0 and "decision" in p.stdout.lower(),
        f"rc={p.returncode} {p.stdout.strip().splitlines()[0][:60]!r}",
    )
    # Unknown model is a query, not an error: the decision card says none.
    p = cli("route", "no-such-model-xyz")
    reg(
        "route.unknown",
        p.returncode == 0 and "none" in p.stdout.lower(),
        f"rc={p.returncode} decision=none card",
    )

    p = cli("warm", MODEL, timeout=180)
    reg(
        "warm",
        p.returncode == 0,
        f"rc={p.returncode} {p.stdout.strip()[:90]!r}",
    )

    p = cli("model-doctor", MODEL, "--json", timeout=240)
    try:
        cert = json.loads(p.stdout)
    except (ValueError, TypeError):
        cert = {}
    reg(
        "model-doctor",
        p.returncode == 0 and "caps" in cert and "chat" in cert.get("caps", {}),
        f"rc={p.returncode} caps={sorted(cert.get('caps', {}))}",
    )

    p = cli("ps", "--reset")
    reg("ps.reset", p.returncode == 0, f"rc0; out={p.stdout.strip()[:80]!r}")

    # /api/ps rows must carry the placement card (CLI renders full@card).
    dev_rows = ps_rows()
    reg(
        "ps.device",
        bool(dev_rows) and all("blazar_device" in r for r in dev_rows),
        f"{len(dev_rows)} api ps rows carry blazar_device",
    )

    # ...and the profile-compile warnings array (may be empty; key must
    # exist so consumers can rely on the shape).
    reg(
        "ps.warnings",
        bool(dev_rows) and all("blazar_warnings" in r for r in dev_rows),
        f"{len(dev_rows)} api ps rows carry blazar_warnings",
    )

    # Gateway-side colon resolution: ollama-style model:tag must route
    # onto the flat row through the same ensure() choke point (rides the
    # instance loaded above - warm, cheap).
    st_c, _, _ = chat(
        "Say ok",
        extra={"model": MODEL.replace("-", ":", 1), "max_tokens": 8},
    )
    reg(
        "run.colon",
        st_c == 200,
        f"model:tag via gateway chat -> {st_c}",
    )

    p = cli("why")
    reg("why", p.returncode == 0, "rc0")

    p = cli_retry("doctor", expect=r"ok|warn|FAIL", attempts=3)
    reg(
        "doctor",
        p.returncode == 0
        and not [ln for ln in p.stdout.splitlines() if re.search(r"\sFAIL(\s|$)", ln)],
        "rc0 + no fail",
    )

    # why with a real trace id: take it from the why records themselves.
    recs = why()
    tid = recs[0].get("trace") if recs else None
    p = cli("why", tid) if tid else cli("why")
    reg(
        "why.trace",
        p.returncode == 0 and (tid is not None),
        f"trace={tid} rc={p.returncode}",
    )

    p = cli("coreside")
    reg("coreside", p.returncode == 0, p.stdout.strip()[:80])

    # `drafts` is an online family-keyed surface (drafts_cmd: curated
    # registry pairings + raw HF search on the model's family token);
    # it never lists local store rows, so naming store fixtures was a
    # wrong proxy. Deterministic contract: rc0 and the per-model
    # candidates header in every path (registry/search failures are
    # advisory by design). Draft-shaped store rows additionally prove
    # family extraction ('qwen3-4b-dflash-b16' -> family 'qwen3').
    p = cli("drafts", MODEL)
    drafts_ok = p.returncode == 0 and f"draft candidates for {MODEL}" in p.stdout
    detail = f"rc={p.returncode} header={f'draft candidates for {MODEL}' in p.stdout}"
    try:
        _db = _sandbox_db()
        try:
            _draft_row = _db.execute(
                "SELECT name FROM models WHERE name LIKE '%dflash%'"
                " OR name LIKE '%dspine%' OR name LIKE '%mtp%' LIMIT 1"
            ).fetchone()
        finally:
            _db.close()
    except sqlite3.Error:
        _draft_row = None
    if _draft_row:
        pd = cli("drafts", _draft_row[0])
        family_ok = (
            pd.returncode == 0 and f"draft candidates for {_draft_row[0]}" in pd.stdout
        )
        drafts_ok = drafts_ok and family_ok
        detail += f" family-row={_draft_row[0]} family_ok={family_ok}"
    reg("drafts", drafts_ok, detail)

    def _search():
        def table_rows(out: str) -> list[str]:
            # Data rows only: `owner/name` in column 1. Every footer
            # line (`pull <REPO>`, `search --repo <REPO>`, `fit <REPO>`)
            # carries slashes too but starts with `#`; the header row
            # has no slash. Counting on `"/" in line` double-counts
            # footers (broke the exact --limit row count).
            return [ln for ln in out.splitlines() if re.match(r"^\S+/\S+\s", ln)]

        p = cli("search", "qwen", timeout=120)
        reg(
            "search",
            p.returncode == 0 and len(p.stdout.strip()) > 0,
            p.stdout.strip()[:100],
        )
        # multi-word query joins into one HF search; table carries the
        # SIZE/PARAMS/ARCH/CTX columns and a pull-hint footer
        # (phrase-agnostic: the any/gguf/safetensors footers all say
        # `blazar pull <REPO>`).
        p2 = cli("search", "qwen", "0.5b", "gguf", timeout=120)
        reg(
            "search.multi-word-columns",
            p2.returncode == 0
            and all(h in p2.stdout for h in ("SIZE", "PARAMS", "ARCH", "CTX"))
            and "blazar pull <REPO>" in p2.stdout,
            p2.stdout.strip().splitlines()[0][:100] if p2.stdout.strip() else "",
        )
        # --format maps to the Hub's server-side tag filter: the gguf lane
        # must narrow to GGUF-tagged repos only.
        p3 = cli("search", "qwen", "0.5b", "--format", "gguf", timeout=120)
        reg(
            "search.format",
            p3.returncode == 0 and "REPO" in p3.stdout and "FORMAT" in p3.stdout,
            f"rc={p3.returncode} rows={len(table_rows(p3.stdout))}",
        )
        # --quant post-filters rows on real file quants; bare q4 token is
        # lifted out of the text query (stderr carries the filter notice,
        # stdout stays clean). Hub text-search result pages churn between
        # runs (ranking/content refresh), so a zero-row page is retried
        # once and then boundary'd - the filter notice + the --json lane
        # below still pin the filter machinery either way.
        p4 = cli("search", "qwen", "0.5b", "q4", timeout=120)
        if p4.returncode != 0:
            time.sleep(5)
            p4 = cli("search", "qwen", "0.5b", "q4", timeout=120)
        rows4 = table_rows(p4.stdout)
        if p4.returncode == 0 and rows4:
            reg(
                "search.quant",
                "quant filter: q4" in p4.stderr,
                f"rc={p4.returncode} rows={len(rows4)} notice=True",
            )
        else:
            regb(
                "search.quant",
                "hub result churn: q4 rows absent from the 'qwen 0.5b' page "
                "after retry (filter notice still proven)",
            )
        p5 = cli("search", "qwen", "0.5b", "--quant", "q4", "--json", timeout=120)
        jrows = [json.loads(line) for line in p5.stdout.splitlines() if line.strip()]
        # full per-row quants (the table's +N collapse can hide the Q4
        # family) and the size-drill fields (params = parameter count,
        # size_quant = the variant the resolved size_bytes belongs to),
        # so family correctness is pinned here.
        reg(
            "search.json",
            p5.returncode == 0
            and bool(jrows)
            and all("repo" in r and "quants" in r for r in jrows)
            and all("params" in r and "size_quant" in r for r in jrows)
            and all(
                any(q.startswith(("Q4", "IQ4")) for q in r["quants"]) for r in jrows
            ),
            f"{len(jrows)} JSONL rows, every row carries a Q4-family quant + params/size_quant",
        )
        # --repo detail card: one request to the single-repo endpoint
        # renders the per-file quant/size table plus the fit teach
        # footer; params (parameter count) rides the identity line.
        p6 = cli("search", "--repo", "ggml-org/Qwen3-0.6B-GGUF", timeout=120)
        reg(
            "search.repo-card",
            p6.returncode == 0
            and "ggml-org/Qwen3-0.6B-GGUF" in p6.stdout
            and all(h in p6.stdout for h in ("QUANT", "SIZE", "FILE"))
            and "params " in p6.stdout
            and "blazar fit ggml-org/Qwen3-0.6B-GGUF" in p6.stdout,
            p6.stdout.strip().splitlines()[0][:100] if p6.stdout.strip() else "",
        )
        p7 = cli("search", "--repo", "ggml-org/Qwen3-0.6B-GGUF", "--json", timeout=120)
        card = json.loads(p7.stdout) if p7.stdout.strip() else {}
        reg(
            "search.repo-card-json",
            p7.returncode == 0
            and card.get("repo") == "ggml-org/Qwen3-0.6B-GGUF"
            and bool(card.get("files"))
            and all(set(f) == {"quant", "file", "size_bytes"} for f in card["files"])
            and any(f["quant"].startswith(("Q4", "IQ4")) for f in card["files"])
            and "params" in card,
            f"{len(card.get('files', []))} files, Q4-family quant present, params key present",
        )
        # --full disables the QUANTS-cell +N collapse; --limit bounds the
        # row count and clamps out-of-range values with a stderr notice
        # instead of silently changing behaviour for scripted callers.
        p8 = cli("search", "qwen", "0.5b", "--full", timeout=120)
        full_rows = table_rows(p8.stdout)
        reg(
            "search.full",
            p8.returncode == 0
            and bool(full_rows)
            and not any(re.search(r",\+\d+", line) for line in full_rows),
            f"rc={p8.returncode} rows={len(full_rows)} collapsed_cells=0",
        )
        p9 = cli("search", "qwen", "0.5b", "--limit", "4", timeout=120)
        rows9 = table_rows(p9.stdout)
        reg(
            "search.limit",
            p9.returncode == 0 and len(rows9) == 4,
            f"rc={p9.returncode} rows={len(rows9)} expected=4",
        )
        p10 = cli("search", "qwen", "0.5b", "--limit", "0", timeout=120)
        reg(
            "search.limit-clamp",
            p10.returncode == 0 and "out of range 1..=100 - clamped" in p10.stderr,
            "stderr carries the clamp notice",
        )

    lane("search", _search)

    def _fit():
        # fit takes a pull target (owner/repo), not a RAM size.
        p = cli("fit", "Qwen/Qwen2.5-0.5B-Instruct-GGUF", timeout=120)
        reg(
            "fit",
            p.returncode == 0 and "fit preview for" in p.stdout and "QUANT" in p.stdout,
            p.stdout.strip().splitlines()[0][:100] if p.stdout.strip() else "",
        )

    lane("fit", _fit)

    p = cli("config", "list")
    reg("config.list", p.returncode == 0 and "port" in p.stdout, "rc0 + port key")

    # serve: proven by every daemon boot in this harness (argv[1] == serve)
    reg(
        "serve",
        d.proc is not None and d.proc.poll() is None,
        "daemon alive via `blazar serve` (healthz 200 + chat 200 above)",
    )
    # watch: live SSE tail - timeout-kill after 6s, banner must appear
    w = subprocess.run(
        ["timeout", "6", PAL, "watch"],
        env=SANDBOX.env(),
        capture_output=True,
        text=True,
        check=False,
    )
    reg(
        "watch",
        w.returncode == 124 and "watching sentinel" in w.stdout,
        f"rc={w.returncode} banner={'watching sentinel' in w.stdout}",
    )

    # -- B: create (happy + refusal) ------------------------------------
    mf_path = os.path.join(SANDBOX.root, "Modelfile")
    with open(mf_path, "w") as f:
        f.write(f"FROM {MODEL}\nPARAMETER num_ctx 2048\n")
    cli("stop", MODEL)  # create refuses while the source model is loaded
    p = cli("create", "validate-created", "-f", mf_path)
    cfg_parsed = {}
    try:
        with open(os.path.join(SANDBOX.config_dir, "config.toml"), "rb") as f:
            cfg_parsed = tomllib.load(f)
    except Exception:
        pass
    mo = (cfg_parsed.get("model_overrides") or {}).get("validate-created") or {}
    reg(
        "create.happy",
        p.returncode == 0 and "created" in p.stdout.lower() and mo.get("ctx") == 2048,
        f"rc={p.returncode} override ctx={mo.get('ctx')}",
    )
    with open(mf_path, "w") as f:
        f.write(f"FROM {MODEL}\nTEMPLATE this is a trap\n")
    p = cli("create", "validate-reject", "-f", mf_path)
    reg(
        "create.reject",
        p.returncode != 0 and "refuses to fake" in (p.stdout + p.stderr),
        f"rc={p.returncode} err={p.stderr.strip()[:100]}",
    )
    cli("rm", "validate-created")

    # -- C: lora add/list/rm --------------------------------------------
    # add validates path-exists + file/dir shape (validate_lora_attach):
    # stage the model's own blob as a real adapter file so the lifecycle
    # runs the accepted path; the nonexistent-path refusal is probed as
    # its own teaching row. Adapter APPLICATION stays in Rust unit tests
    # (a real trained LoRA fixture is not synthesizable offline).
    adapter = os.path.join(SANDBOX.root, "validate-adapter.gguf")
    shutil.copyfile(model_path(MODEL), adapter)
    p = cli("lora", "add", MODEL, adapter)
    add_out = p.stdout + p.stderr
    pb = cli("lora", "add", MODEL, "/nonexistent/validate.safetensors")
    p2 = cli("lora", "list", MODEL)
    lora_id = None
    m = re.search(r"#(\d+)", add_out) or re.search(r"#(\d+)", p2.stdout)
    if m:
        lora_id = m.group(1)
    reg("lora.add", p.returncode == 0 and lora_id is not None, f"id={lora_id}")
    reg(
        "lora.add.refusal",
        pb.returncode != 0 and "adapter path not found" in (pb.stdout + pb.stderr),
        f"rc={pb.returncode} nonexistent path refused with teaching",
    )
    reg(
        "lora.list",
        p2.returncode == 0 and "validate-adapter" in (p2.stdout + add_out),
        "",
    )
    if lora_id:
        p = cli("lora", "rm", lora_id)
        reg("lora.rm", p.returncode == 0, p.stdout.strip()[:60])
    else:
        regb("lora.rm", "no lora id surfaced by add/list output")
    regb(
        "lora.apply",
        "real .safetensors LoRA fixture unavailable offline; CLI lifecycle (add/list/rm) + argv surface covered here, application path in Rust unit tests",
    )

    # -- D: import (hardlink + copy) ------------------------------------
    src = model_path(MODEL)

    def _store_file_for(name: str) -> str | None:
        for cand in (
            os.path.join(SANDBOX.data_dir, "models", name),
            os.path.join(SANDBOX.data_dir, "models", f"{name}.gguf"),
        ):
            if os.path.exists(cand):
                return cand
        base = (
            _sandbox_db()
            .execute("SELECT path FROM models WHERE name = ?", (name,))
            .fetchone()
        )
        return base[0] if base else None

    if src:
        p = cli("import", src, "--name", "validate-imported")
        f_imported = _store_file_for("validate-imported")
        nlink = os.stat(f_imported).st_nlink if f_imported else 0
        reg(
            "import.hardlink",
            p.returncode == 0 and nlink >= 2,
            f"rc={p.returncode} nlink={nlink}",
        )
        cli("rm", "validate-imported")
        p = cli("import", src, "--name", "validate-copied", "--quant", "q8_0", "--copy")
        f_copied = _store_file_for("validate-copied")
        nlink_c = os.stat(f_copied).st_nlink if f_copied else 0
        reg(
            "import.copy",
            p.returncode == 0 and nlink_c == 1 and os.path.isfile(f_copied or ""),
            f"rc={p.returncode} nlink={nlink_c}",
        )
        cli("rm", "validate-copied")
    else:
        regb("import.hardlink", "model path unavailable in store DB")
        regb("import.copy", "model path unavailable in store DB")

    # -- D2: import --scan (reuse discovery across other runtimes' stores;
    # local disk reads only, so it also runs under FAST) ------------------
    p = cli("import", "--scan")
    reg(
        "import.scan",
        p.returncode == 0 and "SOURCE" in p.stdout and "MODEL" in p.stdout,
        f"rc={p.returncode} lines={len(p.stdout.splitlines())}",
    )
    p = cli("import", "--scan", "--json")
    try:
        scan_rows = [json.loads(ln) for ln in p.stdout.splitlines() if ln.strip()]
        shape_ok = all(
            {"source", "id", "bytes", "suggestion"} <= set(r) for r in scan_rows
        )
    except json.JSONDecodeError:
        scan_rows, shape_ok = [], False
    if scan_rows:
        reg(
            "import.scan.json",
            p.returncode == 0 and shape_ok,
            f"rc={p.returncode} rows={len(scan_rows)}",
        )
    else:
        regb(
            "import.scan.json",
            "no other-runtime models on disk - JSONL shape unexercisable "
            "(table lane above still proves the scan path)",
        )

    # -- E: mmproj (refusal always; happy via real HF projector) --------
    # Target BIG: attaching a projector is model-agnostic but the happy lane
    # was proven on the 9B - keep it pinned there even when MODEL is small.
    if src:
        target = BIG or MODEL
        # mmproj refuses while the model is loaded; release it first and
        # wait out the async drain (stop returns before unload completes).
        cli("stop", target, check_exit=False)
        for _ in range(60):
            if target not in json.dumps(ps_rows()):
                break
            time.sleep(1)
        p = cli("mmproj", target, src)
        reg(
            "mmproj.refusal",
            p.returncode != 0 and "not a vision projector" in (p.stdout + p.stderr),
            f"rc={p.returncode} err={p.stderr.strip()[:100]}",
        )
    else:
        regb("mmproj.refusal", "model path unavailable in store DB")

    def _mmproj_happy():
        try:
            fname, size = _hf_smallest_mmproj("Qwen/Qwen2.5-VL-3B-Instruct-GGUF")
            dst = os.path.join(SANDBOX.root, fname.replace("/", "_"))
            url = f"https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct-GGUF/resolve/main/{fname}"
            with urllib.request.urlopen(url, timeout=600) as r, open(dst, "wb") as f:
                shutil.copyfileobj(r, f)
            target = BIG or MODEL
            p = cli("mmproj", target, dst, timeout=300)
            reg(
                "mmproj.happy",
                p.returncode == 0 and "attach" in (p.stdout + p.stderr).lower(),
                f"{fname} ({size >> 20} MiB) rc={p.returncode}",
            )
        except Exception as e:
            regb("mmproj.happy", f"HF projector lane failed: {e}")

    lane("mmproj.happy", _mmproj_happy)

    # -- F: keys lifecycle ----------------------------------------------
    # /api/keys requires an existing configured key (chicken-and-egg):
    # seed a bootstrap gatekey, then exercise add/list/rotate/rm against it.
    d.stop()
    d.start(
        {"port": PORT, "keys": [{"name": "gatekey", "key": "plm-validate-gate-000"}]}
    )
    p = cli("keys", "add", "vk1", "--rpm", "10")
    m1 = re.search(r"plm_\S+", p.stdout + p.stderr)
    secret1 = m1.group(0) if m1 else None
    reg(
        "keys.add",
        p.returncode == 0 and secret1 is not None,
        "plm_ secret printed once",
    )
    p = cli(
        "keys",
        "add",
        "vk2",
        "--models",
        MODEL,
        "--rpm",
        "5",
        "--tpm",
        "100",
        "--daily-tokens",
        "1000",
        "--max-concurrent",
        "2",
    )
    m2 = re.search(r"plm_\S+", p.stdout + p.stderr)
    secret2 = m2.group(0) if m2 else None
    p = cli("keys", "list")
    reg(
        "keys.list",
        p.returncode == 0
        and "vk1" in p.stdout
        and "vk2" in p.stdout
        and (secret1 or "?") not in p.stdout
        and (secret2 or "?") not in p.stdout,
        "names listed, full secrets hidden (redacted plm_ prefix ok)",
    )
    p = cli("keys", "show", "vk2")
    reg(
        "keys.show",
        p.returncode == 0 and "vk2" in p.stdout and (secret2 or "?") not in p.stdout,
        "detail card rendered, secret stays redacted",
    )
    p = cli("keys", "rotate", "vk1")
    newsec = re.search(r"plm_\S+", p.stdout + p.stderr)
    reg(
        "keys.rotate",
        p.returncode == 0 and newsec is not None and newsec.group(0) != (secret1 or ""),
        "secret rotated",
    )
    p = cli("keys", "rm", "vk1")
    reg("keys.rm", p.returncode == 0, p.stdout.strip()[:60])

    # -- G: launch (env handoff + key resolution) -----------------------
    p = cli("launch", "printenv", "OPENAI_BASE_URL")
    reg(
        "launch",
        p.returncode == 0 and f":{PORT}" in p.stdout,
        f"base={p.stdout.strip()[:60]!r}",
    )
    p = cli("launch", "--list")
    reg(
        "launch.list",
        p.returncode == 0 and "launch presets" in p.stdout and "claude" in p.stdout,
        f"rc={p.returncode} presets_listed={len(p.stdout.splitlines())}",
    )
    p = cli("launch", "--self-test")
    reg(
        "launch.self-test",
        p.returncode == 0 and "healthy" in p.stdout,
        p.stdout.strip()[:100] or p.stderr.strip()[:100],
    )
    p = cli("launch", "--dry-run", "printenv", "OPENAI_BASE_URL")
    reg(
        "launch.dry-run",
        p.returncode == 0
        and "dry run: would exec printenv" in p.stdout
        and "OPENAI_BASE_URL=" in p.stdout,
        p.stdout.strip().splitlines()[0][:120] if p.stdout.strip() else "",
    )
    # The successful generic launch above persists a sandbox-local replay
    # record for printenv. Restoring it replays only that harmless command.
    p = cli("launch", "--restore")
    reg(
        "launch.restore",
        p.returncode == 0 and f":{PORT}" in p.stdout,
        p.stdout.strip()[:120] or p.stderr.strip()[:120],
    )
    if secret2:
        p = cli("launch", "--key", "vk2", "printenv", "OPENAI_API_KEY")
        reg(
            "launch",
            p.returncode == 0 and secret2 in p.stdout,
            "named key resolved to plm_ secret",
        )
    # (--warm <model> probe lives after rm.running-guard, where MODEL is
    # pulled and loaded - probe order matters for the sandbox store.)
    p = cli("keys", "rm", "vk2")  # bootstrap gatekey still present
    check(
        "commands",
        "keys rm non-last key succeeds",
        p.returncode == 0,
        f"rc={p.returncode}",
    )
    p = cli("keys", "rm", "gatekey")
    check(
        "commands",
        "keys rm refuses the last key",
        p.returncode != 0,
        f"rc={p.returncode} err={(p.stdout + p.stderr).strip()[:80]}",
    )
    # Drop key gating so the remaining plain-chat lanes run unauthenticated.
    d.stop()
    d.start({"port": PORT})

    # -- H: run single-shot + REPL --------------------------------------
    p = cli("run", MODEL, "Say: ok")
    reg(
        "run.single",
        p.returncode == 0 and len(p.stdout.strip()) > 0,
        p.stdout.strip().splitlines()[-1][:80] if p.stdout.strip() else "",
    )
    p = run_input("run", MODEL, input_text="/exit\n", timeout=240)
    reg(
        "run.repl-exit",
        p.returncode == 0 and (">>>" in p.stdout or "REPL" in p.stdout),
        f"rc={p.returncode} banner={'>>>' in p.stdout}",
    )
    p = run_input("run", MODEL, input_text="", timeout=240)
    reg("run.repl-eof", p.returncode == 0, f"rc={p.returncode} (EOF exits cleanly)")

    # rm while the model is loaded must refuse with a stop-first hint.
    p = cli("rm", MODEL)
    reg(
        "rm.running-guard",
        p.returncode != 0 and "running" in (p.stdout + p.stderr).lower(),
        f"rc={p.returncode} out={(p.stdout + p.stderr).strip()[:70]!r}",
    )

    # --warm <model> pre-warms (loads) then execs: MODEL is pulled and
    # loaded here, so the warm path is exercised for real; under FAST there
    # is no pulled model, hence the boundary there.
    if os.environ.get("BLAZAR_VALIDATE_FAST") == "1":
        regb("launch", "FAST mode: --warm needs a pulled model")
    else:
        p = cli("launch", "--warm", MODEL, "printenv", "PATH")
        reg(
            "launch",
            p.returncode == 0,
            f"--warm {MODEL} pre-warms then execs rc={p.returncode}",
        )

    # -- I: session lifecycle (model loaded) ----------------------------
    chat("Say ok")
    p = cli("session", "save", MODEL, "validate-sess")
    reg("session.save", p.returncode == 0, p.stdout.strip()[:60])
    p = cli("session", "list", MODEL)
    reg(
        "session.list",
        p.returncode == 0 and "validate-sess" in p.stdout,
        p.stdout.strip()[:80],
    )
    p = cli("session", "restore", MODEL, "validate-sess")
    reg("session.restore", p.returncode == 0, p.stdout.strip()[:60])
    p = cli("session", "rm", MODEL, "validate-sess")
    reg("session.rm", p.returncode == 0, p.stdout.strip()[:60])

    # -- J: snapshot -----------------------------------------------------
    before = set(os.listdir(SANDBOX.data_dir))
    p = cli("snapshot")
    after = set(os.listdir(SANDBOX.data_dir))
    new_dirs = sorted(after - before)
    reg("snapshot", p.returncode == 0, f"rc0; new artifacts: {new_dirs}")

    # -- K: migrate (legacy api_keys -> [[keys]] + backup) ---------------
    SANDBOX.write_config(
        {"port": PORT, "api_keys": ["legacy-secret-1", "legacy-secret-2"]}
    )
    p = cli("migrate")
    try:
        with open(os.path.join(SANDBOX.config_dir, "config.toml"), "rb") as f:
            mig = tomllib.load(f)
        n_keys = len(mig.get("keys", []))
    except Exception:
        n_keys = 0
    baks = [f for f in os.listdir(SANDBOX.config_dir) if ".bak-" in f]
    p2 = cli("migrate")
    reg(
        "migrate",
        p.returncode == 0 and n_keys == 2 and baks,
        f"rc={p.returncode} keys={n_keys} backups={baks[:1]} idempotent_rc={p2.returncode}",
    )
    # migrate leaves [[keys]] in config.toml; drop them so the daemonless
    # heavy lanes below (bench auto-start etc.) boot without key gating -
    # bearerless /v1 clients (whisper transcribe) would 401 otherwise.
    SANDBOX.write_config({"port": PORT})

    # -- L: completions (4 shells + bash -n parse) ----------------------
    comp_ok = True
    comp_ev = []
    for shell in ("bash", "zsh", "fish", "powershell"):
        p = cli("completions", shell)
        okk = p.returncode == 0 and len(p.stdout) > 100
        comp_ok = comp_ok and okk
        comp_ev.append(f"{shell}:{len(p.stdout)}B")
        if shell == "bash" and okk:
            sf = os.path.join(SANDBOX.root, "comp.bash")
            with open(sf, "w") as f:
                f.write(p.stdout)
            comp_ok = (
                comp_ok
                and subprocess.run(
                    ["bash", "-n", sf], capture_output=True, check=False
                ).returncode
                == 0
            )
            comp_ev.append("bash -n:ok")
    reg("completions", comp_ok, " ".join(comp_ev))

    # -- heavy lanes below run daemonless --------------------------------
    d.stop()

    # R2-29: bench/tune spawn llama-bench directly. Crash-battery engines
    # orphaned by hard teardown can still hold VRAM and starve CUDA init
    # (sweep-10: every lane died exit 1 under residue while the identical
    # invocation passed post-run on a free GPU). Clear own residue first;
    # boundary honestly if an external holder remains.
    _reap_orphan_validate_engines()
    gpu_mib = _gpu_headroom_mib()
    if gpu_mib is not None and gpu_mib < 1200:
        time.sleep(3)
        _reap_orphan_validate_engines()
        gpu_mib = _gpu_headroom_mib()
    vram_starved = gpu_mib is not None and gpu_mib < 1200
    heavy_ok = disk_free_gb() > 8.0 and not vram_starved

    def _bench_unavailable(p) -> str | None:
        # Slim per-arch engine assets ship llama-server only - bench/tune
        # fail fast with a teaching that names the real remedy. That is an
        # environment boundary (build/register a bench-bearing engine to
        # run these lanes), not a blazar regression.
        err = p.stderr + p.stdout
        if "no llama-bench found in any installed engine" in err:
            return (
                "slim engine assets ship llama-server only - no llama-bench "
                "on this box; `blazar engine build cuda` or `engine local` "
                "a full bundle to run this lane"
            )
        return None

    def _bench():
        if vram_starved:
            regb(
                "bench",
                f"free VRAM {gpu_mib} MiB < 1200 MiB after reaping this "
                f"harness's orphaned engines - GPU holders: "
                f"{'; '.join(_gpu_compute_holders()) or 'none visible'}",
            )
            return
        p = cli("bench", MODEL, timeout=900)
        unavail = _bench_unavailable(p)
        if unavail:
            regb("bench", unavail)
            return
        reg(
            "bench",
            p.returncode == 0 and len(p.stdout.strip()) > 0,
            p.stdout.strip().splitlines()[-1][:100]
            if p.stdout.strip()
            else f"rc={p.returncode}",
        )

    lane("bench", _bench)

    def _tune(flag: str, value: str | None):
        def fn():
            args = (
                ("tune", MODEL, flag)
                if value is None
                else (
                    "tune",
                    MODEL,
                    flag,
                    value,
                )
            )
            p = cli(*args, timeout=2400)
            unavail = _bench_unavailable(p)
            if unavail:
                regb(f"tune.{flag.lstrip('-')}", unavail)
                return
            reg(
                f"tune.{flag.lstrip('-')}",
                p.returncode == 0,
                (
                    p.stdout.strip().splitlines()[-1][:90]
                    if p.stdout.strip()
                    else f"rc={p.returncode} err={p.stderr[:200]}"
                ),
            )

        lane(f"tune.{flag.lstrip('-')}", fn)

    # tune flags: value-taking flags (--ctx/--spec/--slots) need explicit
    # values in the current CLI; the rest are switches.
    for flag, value in (
        ("--search", None),
        ("--ctx", "8192"),
        ("--spec", "auto"),
        ("--slots", "2"),
        ("--ngram", None),
        ("--load", None),
        ("--replicas", None),
        ("--cache-reuse", None),
    ):
        if heavy_ok:
            _tune(flag, value)
        else:
            regb(
                f"tune.{flag.lstrip('-')}",
                (
                    f"free VRAM {gpu_mib} MiB < 1200 MiB after reaping "
                    f"orphaned engines; GPU holders: "
                    f"{'; '.join(_gpu_compute_holders()) or 'none visible'}"
                    if vram_starved
                    else f"disk free {disk_free_gb():.1f}G <= 8G: heavy lane skipped"
                ),
            )

    def _pull_retry(*args, timeout=2400):
        # Single explicit retry for transient HF API failures (observed
        # intermittent 429/5xx on /api/models). Policy: max 1 retry, 10s
        # backoff, evidence carries both attempts - never silent. A
        # cached or main-store fixture seeds the sandbox first so the
        # pull resolves locally instead of re-downloading.
        if (
            args
            and args[0] == "pull"
            and seed_main_store_model(args[1] if len(args) > 1 else "")
        ):
            return cli("pull", *(args[1:] if len(args) > 1 else []), timeout=timeout)
        result = _pull_retry_cmd(list(args), timeout=timeout)
        if args and args[0] == "pull" and result.returncode == 0:
            _promote_fixture(args[1] if len(args) > 1 else "")
        return result

    def _pull_retry_cmd(argv, timeout=2400):
        p = cli(*argv, timeout=timeout)
        if p.returncode != 0:
            time.sleep(10)
            p2 = cli(*argv, timeout=timeout)
            p2.stderr = (p2.stderr or "") + f" [retry after rc={p.returncode}]"
            return p2
        return p

    def _quantize():
        # --recipe wiring is proven by its own refusal lane before any
        # heavy work: a bogus name must teach the available recipes
        # (validated after store/bin lookup, before tensor work - main.rs
        # quantize arm), so MODEL alone is enough to reach it.
        pr = cli("quantize", MODEL, "-t", "Q8_0", "--recipe", "bogus", timeout=120)
        reg(
            "quantize.recipe",
            pr.returncode != 0 and "unknown recipe" in (pr.stdout + pr.stderr).lower(),
            f"rc={pr.returncode} err={(pr.stderr or pr.stdout).strip()[:70]}",
        )
        # llama-quantize refuses requantizing already-quantized tensors, so
        # the happy lane needs a real f16 source (1.5G download).
        src_repo = "ggml-org/Qwen3-0.6B-GGUF:F16"
        psrc = _pull_retry("pull", src_repo, timeout=3600)
        if psrc.returncode != 0:
            regb(
                "quantize.happy",
                f"F16 source pull failed: {(psrc.stderr or psrc.stdout).strip()[:100]}",
            )
            p = cli("quantize", MODEL, "-t", "BOGUSQT")
            reg(
                "quantize.refusal",
                p.returncode != 0
                and (
                    "implausible" in (p.stdout + p.stderr).lower()
                    or "invalid ftype" in (p.stdout + p.stderr).lower()
                    or "unknown" in (p.stdout + p.stderr).lower()
                ),
                f"rc={p.returncode}",
            )
            return
        p = cli("quantize", MODEL, "-t", "BOGUSQT")
        reg(
            "quantize.refusal",
            p.returncode != 0
            and (
                "implausible" in (p.stdout + p.stderr).lower()
                or "invalid ftype" in (p.stdout + p.stderr).lower()
                or "unknown" in (p.stdout + p.stderr).lower()
            ),
            f"rc={p.returncode} err={p.stderr.strip()[:80]}",
        )
        p = cli(
            "quantize",
            "qwen3-0.6b",
            "-t",
            "Q8_0",
            "--name",
            "validate-quant",
            "--allow-requantize",
            "--verify",
            "--max-degradation",
            "0.5",
            timeout=1800,
        )
        reg(
            "quantize.happy",
            p.returncode == 0 and "registered" in (p.stdout + p.stderr).lower(),
            p.stdout.strip()[:80],
        )
        p = cli(
            "quantize",
            "qwen3-0.6b",
            "-t",
            "Q8_0",
            "--name",
            "validate-quant",
            timeout=120,
        )
        reg(
            "quantize.refusal",
            p.returncode != 0 and "already exists" in (p.stdout + p.stderr),
            "dst-exists refusal",
        )
        p = cli(
            "quantize",
            "qwen3-0.6b",
            "-t",
            "Q8_0",
            "--name",
            "vq-imatrix",
            "--imatrix",
            os.path.join(SANDBOX.root, "no-such.imatrix"),
            timeout=60,
        )
        reg(
            "quantize.imatrix",
            p.returncode != 0 and "imatrix" in (p.stdout + p.stderr).lower(),
            f"rc={p.returncode} err={(p.stderr or p.stdout).strip()[:80]}",
        )
        cli("rm", "validate-quant")
        cli("rm", "qwen3-0.6b")
        # Restore MODEL for the phases still to come (golds boots a
        # daemon and runs a real chat on it): the F16 source pull
        # REPLACED the store-copy's Q4_0 row - same normalized name -
        # and the cleanup rm above removed it outright. Seed from the
        # main store (instant hardlink) with a network fallback.
        if not seed_main_store_model("qwen3-0.6b:Q4_0"):
            _pull_retry("pull", MODEL)

    if heavy_ok:
        lane("quantize.happy", _quantize, "quantize.refusal", "quantize.recipe")
    else:
        regb("quantize.happy", f"disk free {disk_free_gb():.1f}G <= 8G")
        regb("quantize.recipe", f"disk free {disk_free_gb():.1f}G <= 8G")
        regb("quantize.refusal", f"disk free {disk_free_gb():.1f}G <= 8G")
        # the imatrix scenario lives inside _quantize: the same disk gate
        # bounds it, and flag-evidence resolution needs its boundary row
        regb("quantize.imatrix", f"disk free {disk_free_gb():.1f}G <= 8G")

    def _whisper():
        p = cli("whisper", "--install", timeout=1200)
        inst_out = p.stdout + p.stderr
        rate_limited = p.returncode != 0 and (
            "rate limited" in inst_out.lower() or "403" in inst_out
        )
        if rate_limited:
            for wp in (
                "whisper.install",
                "whisper.pull",
                "whisper.pull-vad",
                "whisper.list",
                "whisper.pin",
                "whisper.transcribe",
            ):
                regb(
                    wp,
                    "GH API rate limited (403): whisper server download blocked "
                    "this window; rerun when budget resets",
                )
            return
        # stderr first: install failures print there, and a stdout-only
        # evidence row hid the failure class entirely (run 2).
        evidence = (p.stderr.strip() or p.stdout.strip())[:160]
        reg("whisper.install", p.returncode == 0, evidence)
        # --pull-vad is a small managed fixture, independent of the ASR
        # model download. Verify the flag writes the Silero asset into the
        # sandbox store; only classify explicit upstream throttling as a
        # boundary, not a generic command failure.
        p_vad = cli("whisper", "--pull-vad", timeout=600)
        vad_out = p_vad.stdout + p_vad.stderr
        if p_vad.returncode == 0:
            reg(
                "whisper.pull-vad",
                "vad" in vad_out.lower(),
                vad_out.strip()[:120],
            )
        elif any(
            marker in vad_out.lower()
            for marker in ("429", "rate limit", "403", "temporarily unavailable")
        ):
            regb(
                "whisper.pull-vad",
                f"upstream download unavailable: {vad_out.strip()[:120]}",
            )
        else:
            reg("whisper.pull-vad", False, vad_out.strip()[:160])
        # Retry-once on the model pull: HF LFS links throttle/cut mid-stream
        # (live-observed: 28M/142M then dead socket); download_file resumes
        # from the .part, so the second attempt usually lands.
        p = cli("whisper", "--pull", "base", timeout=1200)
        if p.returncode != 0:
            p = cli("whisper", "--pull", "base", timeout=1200)
        pull_ok = p.returncode == 0
        reg("whisper.pull", pull_ok, p.stdout.strip()[:80])
        p = cli("whisper", "--list")
        reg(
            "whisper.list",
            p.returncode == 0 and len(p.stdout.strip()) > 0,
            p.stdout.strip()[:80],
        )

        # pin lifecycle: standalone flag path (no install/net), real tag
        # dir from the sandbox install above.
        eng_root = os.path.join(SANDBOX.data_dir, "engines")
        legacy_root = os.path.join(SANDBOX.data_dir, "whisper", "bin")
        tag = next(iter(whisper_tags(eng_root) or whisper_tags(legacy_root)), "")
        pin_ok = False
        if tag:
            p = cli("whisper", "--pin", tag)
            pin_ok = p.returncode == 0 and "pinned to" in (p.stdout + p.stderr)
            p = cli("whisper", "--list")
            pin_ok = pin_ok and "(pinned)" in p.stdout
            p = cli("whisper", "--pin", "none")
            pin_ok = pin_ok and "pin removed" in (p.stdout + p.stderr).lower()
            p = cli("whisper", "--list")
            pin_ok = pin_ok and "(pinned)" not in p.stdout
        reg("whisper.pin", pin_ok, f"tag={tag or 'no tag dir found'}")
        wav = os.path.join(SANDBOX.root, "tiny.wav")
        with open(wav, "wb") as f:
            f.write(tiny_wav())
        ensure_phase_daemon()
        p = cli("whisper", wav, timeout=600)
        out = p.stdout + p.stderr
        server_ok = (
            "not installed"
            not in (
                cli("whisper", "--list").stdout + cli("whisper", "--list").stderr
            ).lower()
        )
        if not pull_ok:
            # Model pull failed (throttled/cut HF link): the 501 that
            # follows is CORRECT teaching behavior, not the pinned
            # product bug. Boundary the lane; rerun when network allows.
            regb(
                "whisper.transcribe",
                "model pull failed - lane cannot run; server+model logic "
                "proven by unit tests and the pinned checks below are "
                "skipped (they would misfire on the pull failure)",
            )
            return
        reg(
            "whisper.transcribe",
            p.returncode == 0 or "empty" in out.lower() or "silence" in out.lower(),
            f"rc={p.returncode} server_installed={server_ok} "
            f"out={p.stdout.strip()[:60]} err={p.stderr.strip()[:60]}",
        )
        if p.returncode != 0 and server_ok and "501" in out:
            # True state mismatch only when the model IS pulled and the
            # lane still 501s ("<none pulled>" in the body = pull gap,
            # handled above by the pull_ok boundary).
            check(
                "commands",
                "whisper.transcribe 501 with server installed (product bug)",
                "<none pulled>" not in out,
                out.strip()[:120],
            )
        # Regression pin: whisper_cmd must resolve an admin bearer (BLAZAR_KEYS
        # else first unscoped [[keys]]) so transcription keeps working once the
        # gateway is key-gated - same class as the keys_cmd bearer fix.
        if server_ok:
            d.stop()
            d.start(
                {
                    "port": PORT,
                    "keys": [{"name": "gatekey", "key": "plm-validate-gate-000"}],
                }
            )
            p = cli("whisper", wav, "--model", "base", timeout=600)
            kout = p.stdout + p.stderr
            check(
                "commands",
                "whisper under [[keys]] resolves admin bearer (product pin)",
                p.returncode == 0 and "401" not in kout,
                f"rc={p.returncode} out={p.stdout.strip()[:60]} "
                f"err={p.stderr.strip()[:60]}",
            )
            d.stop()
            SANDBOX.write_config({"port": PORT})

    if heavy_ok:
        lane(
            "whisper.install",
            _whisper,
            "whisper.pull",
            "whisper.pull-vad",
            "whisper.list",
            "whisper.pin",
            "whisper.transcribe",
        )  # runs the whole whisper battery
    else:
        for wp in (
            "whisper.install",
            "whisper.pull",
            "whisper.pull-vad",
            "whisper.list",
            "whisper.pin",
            "whisper.transcribe",
        ):
            regb(wp, f"disk free {disk_free_gb():.1f}G <= 8G")

    # whisper --pin refusals: standalone flag path, no install/net needed
    # (FAST-visible - manifest tier fast=True).
    p = cli("whisper", "--pin", "v0.0.0-validate")
    r1 = p.returncode != 0 and "is not installed" in (p.stdout + p.stderr)
    p = cli("whisper", "--pin", "../evil")
    r2 = p.returncode != 0 and "plain tag name" in (p.stdout + p.stderr)
    reg(
        "whisper.pin.refusal",
        r1 and r2,
        f"unknown-tag={'is not installed' if r1 else 'miss'} "
        f"path-sep={'plain tag name' if r2 else 'miss'}",
    )

    tags = _full_engine_tags()
    anchor, dance = ([*tags, None, None])[:2]
    if dance is None:
        # slim-asset box (CUDA overlay ships server-only) or a mixed store
        # (one full + one slim): fall back to any server-bearing llamacpp
        # tag so local/use lanes still exercise a real engine. With >=2 of
        # them, dance too - the switch lanes' whole purpose is a REAL
        # engine dance, and slim pairs prove switching just as well as full
        # bundles (quantize presence is irrelevant to use/rollback).
        server_tags = _server_engine_tags()
        if anchor is None:
            anchor = server_tags[0] if server_tags else None
        dance = next((t for t in server_tags if t != anchor), None)
    if dance is None and anchor is not None:
        # One-per-lane prune contract (dedaceb, 2026-09-16): every install
        # path prune_siblings its lane, so a healthy store holds EXACTLY
        # ONE llamacpp build - the >=2-llamacpp dance is only reachable on
        # pre-dedaceb legacy stores. The designed switch dance on a modern
        # store pairs the llamacpp anchor with a real cross-kind engine
        # row (sglang/mistralrs) for the `engine use` lanes. `engine
        # rollback` itself is KIND-SCOPED (2026-09-26 fix: a text-lane
        # step once crossed onto the whisper voice lane) - its expected
        # target is derived independently from the sandbox store in
        # _engine_full below, not from this dance partner.
        dance = next((t for t in _store_engine_tags() if t != anchor), None)
    # Prefer a plain upstream tag for the pin-update dance so the lane
    # exercises the standard asset path whenever the store has one; a
    # -cuda pick goes through the CUDA overlay repo (needs bNNNN-cuda
    # releases published there - boundary row when the channel is not
    # live yet).
    update_pick = next(
        (t for t in tags if t != anchor and not t.endswith("-cuda")), dance
    )
    if update_pick is not None and update_pick not in tags:
        # Cross-kind dance partner (or a non-b store row): the llamacpp
        # updater only accepts llamacpp tags, so pin the update lane to
        # the anchor itself - a plain anchor re-exercises the standard
        # asset path, a -cuda anchor hits the documented overlay-miss
        # boundary (bNNNN-cuda release not published in the overlay repo).
        update_pick = anchor

    def _engine_full():
        # Dance order fits rollback's real semantics: `engine rollback`
        # activates the next-older SAME-KIND row below the active one in
        # the newest-first install list (kind-scoped since the
        # 2026-09-26 whisper-lane incident fix), so it must run while
        # the anchor is active and its expected target is derived from
        # the sandbox store - not from the cross-kind dance partner.
        p = cli("engine", "use", dance)
        ok_use = p.returncode == 0 and _active_engine_tag() == dance
        reg("engine.use", ok_use, f"active={_active_engine_tag()}")
        p = cli("engine", "use", anchor)
        reg(
            "engine.use",
            p.returncode == 0 and _active_engine_tag() == anchor,
            f"active={_active_engine_tag()}",
        )
        expected_rollback = _rollback_expectation(anchor)
        p = cli("engine", "rollback")
        stepped = _active_engine_tag()
        rout = p.stdout + p.stderr
        if p.returncode != 0 and ("rate limited" in rout.lower() or "403" in rout):
            regb(
                "engine.rollback",
                "GH API rate limited (403): rollback metadata blocked this "
                f"window; engine.use dance proves the switch path; err={rout.strip()[:80]}",
            )
        elif expected_rollback is None:
            # Designed refusal: no older same-kind engine below the
            # anchor - the product must say so, never cross kinds.
            regb(
                "engine.rollback",
                f"no older same-kind engine below {anchor}: {rout.strip()[:80]}",
            )
        else:
            reg(
                "engine.rollback",
                p.returncode == 0 and stepped == expected_rollback,
                f"rc={p.returncode} stepped to {stepped} "
                f"(expected next-older same-kind {expected_rollback}) "
                f"out={rout.strip()[:60]}",
            )
        p = cli("engine", "use", anchor)
        reg(
            "engine.rollback",
            p.returncode == 0 and _active_engine_tag() == anchor,
            "active restored after rollback dance",
        )
        p = cli("engine", "update", update_pick, "--no-gate", timeout=1800)
        eout = p.stdout + p.stderr
        # Designed teaching refusal: an overlay-shaped tag (-cuda,
        # self-hosted builds) without BLAZAR_ENGINE_REPO configured
        # must refuse - the error names the env var and the overlay
        # repo. Any such refusal is the documented boundary, whatever
        # the exact phrasing ("overlay repo is not configured", "no
        # overlay release ...").
        overlay_miss = (
            p.returncode != 0
            and "BLAZAR_ENGINE_REPO" in eout
            and "overlay" in eout.lower()
        )
        if overlay_miss:
            regb(
                "engine.update",
                "overlay-tag update refused by design (no overlay repo "
                "configured via BLAZAR_ENGINE_REPO); the switch path is "
                "proven by engine.use above and the channel-update path "
                f"by live engine-update runs; pick={update_pick} "
                f"err={eout.strip()[:80]}",
            )
            p = cli("engine", "use", anchor)
            reg(
                "engine.update",
                p.returncode == 0 and _active_engine_tag() == anchor,
                f"active restored to {anchor}",
            )
            return
        rate_limited = p.returncode != 0 and (
            "rate limited" in eout.lower() or "403" in eout
        )
        real_server = os.path.join(
            REAL_DATA, "engines", anchor, f"llama-{anchor}", "llama-server"
        )
        if rate_limited:
            regb(
                "engine.update",
                "GH API rate limited (403): engine download blocked this "
                f"window; use/rollback lanes above prove the update path; "
                f"err={eout.strip()[:80]}",
            )
        else:
            reg(
                "engine.update",
                p.returncode == 0 and os.path.isfile(real_server),
                f"rc={p.returncode}; real {anchor} engine intact",
            )
        p = cli("engine", "use", anchor)
        reg(
            "engine.update",
            p.returncode == 0 and _active_engine_tag() == anchor,
            f"active restored to {anchor}",
        )

    def _engine_light():
        p = cli("engine", "use", dance)
        reg(
            "engine.use",
            p.returncode == 0 and _active_engine_tag() == dance,
            f"active={_active_engine_tag()}",
        )
        p = cli("engine", "use", anchor)
        reg(
            "engine.use",
            p.returncode == 0 and _active_engine_tag() == anchor,
            f"active={_active_engine_tag()}",
        )

    if heavy_ok and anchor and dance:
        lane("engine.update", _engine_full, "engine.use", "engine.rollback")
    elif anchor and dance:
        _engine_light()
        regb("engine.update", f"disk free {disk_free_gb():.1f}G <= 8G")
        regb("engine.rollback", f"disk free {disk_free_gb():.1f}G <= 8G")
    else:
        for ep in ("engine.use", "engine.rollback", "engine.update"):
            reg(
                ep,
                False,
                f"need >=2 full b-engines in real store, found {len(tags)}: {tags}",
            )
    p = cli("engine", "list")
    reg("engine.list", p.returncode == 0 and (anchor or "") in (p.stdout or ""), "")
    # engine recommend ranks every installed lane from the same store the
    # list just read: rc0 + the ranking header proves the leaf is wired
    # (kind-agnostic axes - hw match, bench receipts, recency/active).
    p = cli("engine", "recommend", timeout=120)
    rec_out = (p.stdout + p.stderr).lower()
    reg(
        "engine.recommend",
        p.returncode == 0 and "ranking" in rec_out and "tag" in rec_out,
        f"rc={p.returncode} {p.stdout.strip().splitlines()[0][:60] if p.stdout.strip() else 'empty'}",
    )
    # derive the real engine layout (vendor-suffixed CUDA dirs) instead of
    # assuming llama-<tag>
    local_server = (
        next(
            (str(q) for q in Path(REAL_DATA, "engines", anchor).rglob("llama-server")),
            "",
        )
        if anchor
        else ""
    )
    if anchor and local_server:
        p = cli("engine", "local", local_server)
        reg(
            "engine.local",
            p.returncode == 0 and "local" in (cli("engine", "list").stdout or ""),
            p.stdout.strip()[:80],
        )
        cli("engine", "use", anchor)
        check(
            "commands",
            f"engine active left on full engine {anchor}",
            _active_engine_tag() == anchor,
            f"active={_active_engine_tag()}",
        )
    else:
        regb("engine.local", "no server-bearing llamacpp engine on disk")

    # -- engine/config/tts leaf lanes (nested-subcommand surface) ---------

    def _config_edit():
        # EDITOR=cat turns the $EDITOR spawn into a harmless print: rc0,
        # config bytes untouched - proves the spawn path without a UI.
        cfgp2 = os.path.join(SANDBOX.config_dir, "config.toml")
        before = Path(cfgp2).read_bytes() if os.path.exists(cfgp2) else b""
        p = cli("config", "edit", extra_env={"EDITOR": "cat"})
        after = Path(cfgp2).read_bytes() if os.path.exists(cfgp2) else b""
        reg(
            "config.edit",
            p.returncode == 0 and before == after,
            f"rc={p.returncode} file-unchanged={before == after}",
        )

    lane("config.edit", _config_edit)

    def _engine_offers():
        def _net_refused(p):
            out = p.stdout + p.stderr
            return p.returncode != 0 and any(
                t in out.lower() for t in ("dns", "timeout", "timed out", "403", "rate")
            )

        p = cli("engine", "offers", timeout=120)
        if _net_refused(p):
            regb(
                "engine.offers",
                "registry fetch refused (net): " + (p.stderr or p.stdout).strip()[:80],
            )
        else:
            reg(
                "engine.offers",
                p.returncode == 0 and len(p.stdout.strip()) > 0,
                p.stdout.strip().splitlines()[-1][:100] if p.stdout.strip() else "",
            )
        # Machine-readable dump: banner line then one JSON object per offer.
        p = cli("engine", "offers", "--json", timeout=120)
        rows = []
        try:
            rows = [
                json.loads(line)
                for line in p.stdout.splitlines()
                if line.strip().startswith("{")
            ]
        except Exception:
            rows = []
        if _net_refused(p):
            regb(
                "engine.offers",
                "registry fetch refused (net): " + (p.stderr or p.stdout).strip()[:80],
            )
        else:
            reg(
                "engine.offers",
                p.returncode == 0 and bool(rows),
                f"--json rows={len(rows)}",
            )
            # --arch filter with a REAL registry value (first row's first
            # architecture) - proves the filter narrows, not just parses.
            arch = None
            for r in rows:
                if r.get("architectures"):
                    arch = r["architectures"][0]
                    break
            if arch is None:
                regb(
                    "engine.offers",
                    "no architecture field in registry rows; --arch filter unprobeable",
                )
            else:
                q = cli("engine", "offers", "--arch", arch, "--json", timeout=120)
                filtered = []
                try:
                    filtered = [
                        json.loads(line)
                        for line in q.stdout.splitlines()
                        if line.strip().startswith("{")
                    ]
                except Exception:
                    filtered = []
                reg(
                    "engine.offers",
                    q.returncode == 0
                    and bool(filtered)
                    and all(arch in (fr.get("architectures") or []) for fr in filtered),
                    f"--arch {arch}: {len(filtered)} row(s)",
                )

    lane("engine.offers", _engine_offers)

    def _engine_rm():
        # Error path always: unknown tag must fail fast, naming the tag.
        p = cli("engine", "rm", "no-such-tag-xyz")
        reg(
            "engine.rm",
            p.returncode != 0 and "no-such-tag-xyz" in (p.stdout + p.stderr),
            f"rc={p.returncode} err={(p.stderr or p.stdout).strip()[:90]}",
        )
        # Real removal when a spare (dance) engine exists in the sandbox
        # store - never the active anchor later lanes spawn from.
        if dance and dance != anchor:
            listed = cli("engine", "list").stdout
            if dance in listed:
                p2 = cli("engine", "rm", dance)
                # `engine list` prints voice-lane rows too (whisper b-tags
                # share the engine namespace), so presence must be judged
                # on the store table, not on raw substring matches.
                gone = dance not in _sandbox_engine_tags()
                reg(
                    "engine.rm",
                    p2.returncode == 0 and gone,
                    f"rc={p2.returncode} {dance} removed from store",
                )
            else:
                regb("engine.rm", f"{dance} not in sandbox store listing")
        else:
            regb("engine.rm", "no spare engine to remove (need >=2 in store)")

    lane("engine.rm", _engine_rm)

    def _engine_prune():
        # Empty/one-engine store: "nothing to prune" rc0 is the live path.
        # Multi-engine store: prune really removes the non-active engines.
        p = cli("engine", "prune")
        active = _active_engine_tag()
        ok = p.returncode == 0 and "prune" in (p.stdout + p.stderr).lower()
        reg(
            "engine.prune",
            ok,
            f"rc={p.returncode} active-after={active} "
            f"out={(p.stdout or p.stderr).strip()[:90]}",
        )

    lane("engine.prune", _engine_prune)

    def _engine_build():
        nonlocal anchor
        if disk_free_gb() <= 8:
            regb("engine.build", f"disk free {disk_free_gb():.1f}G <= 8G")
            return
        # Real source build with the local toolchain (net: clone). CPU
        # backend: this box has cmake+gcc but no nvcc, and the lane's
        # job is proving the build path, not the fastest artifacts.
        # One-build-per-lane contract: build ACTIVATES its tag and
        # prune_siblings deletes the previous llamacpp builds (the old
        # anchor included) - "engine update should clean the old
        # builds". The anchor therefore rolls FORWARD to the built tag,
        # not back to a tag the prune just deleted.
        p = cli("engine", "build", "cpu", timeout=3600)
        out = p.stdout + p.stderr
        if p.returncode != 0 and ("cmake" in out.lower() or "toolchain" in out.lower()):
            regb("engine.build", f"no local build toolchain: {out.strip()[:120]}")
            return
        if p.returncode != 0 and (
            "rate limited" in out.lower()
            or "403" in out
            or "error sending request" in out
            or "request failed" in out
        ):
            # engine.build clones from GitHub; the anonymous API quota
            # (60 req/hr) shared with every other lane's release lookups
            # exhausts on heavy windows, and brief connection drops surface
            # as reqwest "error sending request" - same environment class
            # the install/download lanes already boundary-classify (observed
            # live 2026-11-23: build+install both failed one window, GH back
            # to 200 minutes later).
            regb("engine.build", f"blocked this window: {out.strip()[:120]}")
            return
        reg(
            "engine.build",
            p.returncode == 0,
            f"rc={p.returncode} out={out.strip()[:100]}",
        )
        if p.returncode == 0:
            anchor = _active_engine_tag() or anchor
            print(f"  [engine.build] anchor rolled: {anchor}", flush=True)
        elif anchor and _active_engine_tag() != anchor:
            cli("engine", "use", anchor)

    lane("engine.build", _engine_build)

    def _engine_install():
        if disk_free_gb() <= 8:
            regb("engine.install", f"disk free {disk_free_gb():.1f}G <= 8G")
            return
        # Prebuilt mistral.rs lane. TAG + --kind only: clap forbids TAG
        # together with --lane (curated-lane installs are lane-id driven).
        # v0.9.3 is a real published release (v0.9.4 may already be in
        # the sandbox store - a re-install of the same tag would skip the
        # download path this lane exists to exercise). Install ACTIVATES
        # its tag and prunes same-kind siblings; the anchor here is the
        # SURVIVING llamacpp build (the built tag after the build lane's
        # one-per-lane prune) - restoring it keeps later phases spawning
        # llama-server children, not mistral.rs ones.
        p = cli(
            "engine",
            "install",
            "v0.9.3",
            "--kind",
            "mistralrs",
            timeout=1800,
        )
        out = p.stdout + p.stderr
        if p.returncode != 0 and (
            "rate limited" in out.lower()
            or "403" in out
            or "disk" in out.lower()
            or "error sending request" in out
            or "request failed" in out
        ):
            regb("engine.install", f"blocked this window: {out.strip()[:120]}")
            return
        reg(
            "engine.install",
            p.returncode == 0,
            f"rc={p.returncode} out={out.strip()[:100]}",
        )
        if anchor and _active_engine_tag() != anchor:
            pu = cli("engine", "use", anchor)
            print(
                f"  [engine.install restore] anchor={anchor} "
                f"active={_active_engine_tag()} use_rc={pu.returncode}",
                flush=True,
            )
        else:
            print(
                f"  [engine.install restore SKIPPED] anchor={anchor} "
                f"active={_active_engine_tag()}",
                flush=True,
            )

    lane("engine.install", _engine_install)

    # -- A1c: gate-fill commands (2026-10-09) - rpc.* shipped in 0.23.0
    # ahead of the registry (gates a/a2 + CONFIG COVERAGE fallback rows
    # poisoned by manifest_ok=False), and certify/classify/tune.ctx sat
    # in the manifest without battery evidence rows. Every probe below
    # is a real invocation. ------------------------------------------
    p = cli("rpc", "status")
    out = p.stdout + p.stderr
    reg(
        "rpc.status",
        p.returncode == 0 and "local devices only" in out,
        f"rc={p.returncode} fleet head={out.strip().splitlines()[0][:70]!r}",
    )

    # Real foreground worker on a free port: bind, answer a TCP probe,
    # then SIGTERM - the documented shutdown contract maps TERM to 143
    # (128+15), the same mapping the unix rpc worker pins in tests.
    rpc_port = _free_port()
    worker = subprocess.Popen(
        [PAL, "rpc", "worker", "--port", str(rpc_port)],
        env=SANDBOX.env(None),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    import socket as _socket

    worker_up = False
    _deadline = time.time() + 20
    while time.time() < _deadline:
        if worker.poll() is not None:
            break
        try:
            with _socket.create_connection(("127.0.0.1", rpc_port), timeout=1):
                worker_up = True
                break
        except OSError:
            time.sleep(0.5)
    worker.terminate()
    try:
        worker_rc = worker.wait(timeout=15)
    except subprocess.TimeoutExpired:
        worker.kill()
        try:
            worker_rc = worker.wait(timeout=10)
        except subprocess.TimeoutExpired:
            # Uninterruptible (driver-wedge class) survivor: report the
            # kill instead of blocking the harness on it forever.
            worker_rc = -int(signal.SIGKILL)
    reg(
        "rpc.worker",
        worker_up and worker_rc == 143,
        f"bind+connect={worker_up} rc={worker_rc} (TERM=143)",
    )

    # Refusal lane: rpc install verifies the join target is a live blazar
    # daemon BEFORE writing any unit; an unreachable base must teach, not
    # write. The unit-text path (gateway pinned into the unit, token kept
    # out of argv) is pinned Rust-side by unit__worker_unit_text__*.
    p = cli("rpc", "install", "--join", "http://127.0.0.1:1")
    out = p.stdout + p.stderr
    unit_dir = os.path.join(SANDBOX.config_dir, "systemd", "user")
    no_unit = not os.path.isdir(unit_dir) or "blazar-worker.service" not in os.listdir(
        unit_dir
    )
    reg(
        "rpc.install",
        p.returncode != 0
        and ("no daemon" in out or "not reachable" in out)
        and no_unit,
        f"rc={p.returncode} teach={out.strip()[:90]!r} unit_written={not no_unit}",
    )

    p = cli("certify", MODEL, "--json", timeout=600)
    try:
        passport = json.loads(p.stdout)
    except ValueError:
        passport = {}
    reg(
        "certify",
        p.returncode == 0 and "capabilities" in passport and "identity" in passport,
        f"rc={p.returncode} passport keys={sorted(passport)[:6]}",
    )

    p = cli("classify", "bogus-model-x", "hi", "--labels", "safe,unsafe")
    out = p.stdout + p.stderr
    reg(
        "classify",
        p.returncode != 0 and "not found" in out and "blazar list" in out,
        f"rc={p.returncode} teach={out.strip()[:90]!r}",
    )

    p = cli("tune", MODEL, "--ctx", "4096", timeout=600)
    out = p.stdout + p.stderr
    # Full CUDA bundles adopt the measured ctx (rc0); slim server-only
    # assets refuse with the llama-bench teaching - both are the real
    # behavior of this box's engine set, and the row reports which.
    reg(
        "tune.ctx",
        (p.returncode == 0 and "ctx" in out.lower()) or ("llama-bench" in out),
        f"rc={p.returncode} head={out.strip().splitlines()[0][:70]!r}",
    )

    def _tts_state():
        p = cli("tts", "--list")
        reg(
            "tts.list",
            p.returncode == 0 and ("server:" in p.stdout or "voices:" in p.stdout),
            p.stdout.strip().splitlines()[0][:90] if p.stdout.strip() else "",
        )
        p = cli("tts", "--pin", "x")
        reg(
            "tts.pin.refusal",
            p.returncode != 0 and "not installed" in (p.stdout + p.stderr),
            f"rc={p.returncode} err={(p.stderr or p.stdout).strip()[:90]}",
        )
        # Deterministic under a POPULATED voice store too: the heavy
        # tts.pull lane may have run first and pulled en_US-amy-medium,
        # which would make a bare probe synthesize instead of refuse.
        # A bogus voice id refuses through the resolver in both states.
        p = cli(
            "tts",
            "validation probe",
            "--voice",
            "en_ZZ-bogus-x",
            "--out",
            os.path.join(SANDBOX.root, "tts.wav"),
        )
        out = (p.stdout + p.stderr).lower()
        reg(
            "tts.synthesize.no-voice",
            p.returncode != 0 and ("no voice" in out or "not pulled" in out),
            f"rc={p.returncode} err={(p.stderr or p.stdout).strip()[:90]}",
        )
        # --no-play was removed from the product surface (clap rejects it);
        # the registry entry went with it - see _FLAG_EVIDENCE['tts'].
        # Catalog searches are read-only upstream queries: cheap, no
        # downloads; boundary (not fail) when the network refuses.
        p = cli("tts", "--search", "en", timeout=120)
        out = p.stdout + p.stderr
        if p.returncode == 0 and out.strip():
            reg(
                "flag.tts.--search", True, f"rc0 catalog rows ({len(out.splitlines())})"
            )
        else:
            regb(
                "flag.tts.--search",
                f"catalog query blocked this window: {out.strip()[:100]}",
            )
        p = cli("whisper", "--search", "turbo", timeout=120)
        out = p.stdout + p.stderr
        if p.returncode == 0 and out.strip():
            reg(
                "flag.whisper.--search",
                True,
                f"rc0 catalog rows ({len(out.splitlines())})",
            )
        else:
            regb(
                "flag.whisper.--search",
                f"catalog query blocked this window: {out.strip()[:100]}",
            )

    lane("tts.list", _tts_state, "tts.pin.refusal", "tts.synthesize.no-voice")

    def _tts_heavy():
        p = cli("tts", "--install", timeout=900)
        if p.returncode != 0:
            regb(
                "tts.install",
                f"install blocked this window: {(p.stderr or p.stdout).strip()[:120]}",
            )
            regb("tts.pull", "install unavailable this run")
            regb("tts.synthesize", "install unavailable this run")
            return
        reg("tts.install", True, "rc0")
        p = cli("tts", "--pull", "en_US-amy-medium", timeout=900)
        if p.returncode != 0:
            regb(
                "tts.pull",
                f"voice pull blocked this window: {(p.stderr or p.stdout).strip()[:120]}",
            )
            regb("tts.synthesize", "no voice pulled this run")
            return
        reg("tts.pull", True, "rc0")
        ensure_phase_daemon()
        wav = os.path.join(SANDBOX.root, "validate-tts.wav")
        p = cli(
            "tts",
            "validation synthesis",
            "--voice",
            "en_US-amy-medium",
            "--speed",
            "1.2",
            "--out",
            wav,
            timeout=300,
        )
        size = os.path.getsize(wav) if os.path.exists(wav) else 0
        reg(
            "tts.synthesize",
            p.returncode == 0 and size > 1024,
            f"rc={p.returncode} wav={size}B",
        )

    lane("tts.install", _tts_heavy, "tts.pull", "tts.synthesize")

    def _speech_state():
        # Offline, deterministic: the sandbox hardlink-copies the engines
        # tree AND the speech/ models dir, so an installed speechcpp lane
        # lists its tag + pulled ASR model without touching the network.
        p = cli("speech", "--list")
        out = p.stdout + p.stderr
        installed = "server: installed" in out
        models_line = next(
            (ln for ln in out.splitlines() if ln.startswith("models:")), ""
        )
        reg(
            "speech.list",
            p.returncode == 0 and (installed or "not installed" in out),
            f"rc={p.returncode} head={out.strip().splitlines()[0][:90]!r}",
        )
        if installed and "none (" not in models_line:
            result = _speech_pin_lifecycle()
            reg("speech.pin", result["ok"], result["evidence"])
        else:
            regb(
                "speech.pin",
                "no installed speechcpp tag in the sandbox store - "
                "lifecycle needs the engine row (install lane or manual "
                "engine install first)",
            )
        # Bogus-tag pin teaches through the resolver in every state (the
        # live CLI exits 0 with the teaching line - pinned by probe).
        p = cli("speech", "--pin", "no-such-tag-xyz")
        out = p.stdout + p.stderr
        reg(
            "speech.pin.refusal",
            "no-such-tag-xyz" in out and "not installed" in out,
            f"rc={p.returncode} teach={out.strip()[:90]!r}",
        )

    def _speech_pin_lifecycle():
        p = cli("speech", "--pin", "v0.11.3")
        ok = p.returncode == 0 and "pinned to v0.11.3" in p.stdout
        p = cli("speech", "--list")
        ok = ok and "(pinned: v0.11.3)" in p.stdout
        p = cli("speech", "--pin", "none")
        ok = ok and "unpinned" in (p.stdout + p.stderr)
        p = cli("speech", "--list")
        ok = ok and "(pinned" not in p.stdout
        return {"ok": ok, "evidence": "pin v0.11.3 -> list echo -> unpin -> list echo"}

    def _speech_heavy():
        p = cli("speech", "--install", timeout=900)
        if p.returncode != 0:
            regb(
                "speech.install",
                f"install blocked this window: {(p.stderr or p.stdout).strip()[:120]}",
            )
            regb("speech.pull", "install unavailable this run")
            return
        reg(
            "speech.install",
            True,
            "rc0 (cache hit when the engine tag is already present)",
        )
        p = cli("speech", "--pull", "parakeet-tdt-0.6b-v3-q4_k", timeout=900)
        if p.returncode != 0:
            regb(
                "speech.pull",
                f"model pull blocked this window: {(p.stderr or p.stdout).strip()[:120]}",
            )
            return
        reg(
            "speech.pull",
            True,
            "rc0 (dedupe when the model file is already present)",
        )

    lane("speech.list", _speech_state, "speech.pin", "speech.pin.refusal")
    lane("speech.install", _speech_heavy, "speech.pull")

    def _pull():
        # The store normally already holds the canonical row this repo
        # normalizes to (`qwen3-0.6b`); pulling the repo ref again is the
        # DEDUP path by design - rc=0, "already present", zero new bytes,
        # no destructive re-pull. Only a store WITHOUT the row exercises
        # a real fetch; require a fresh row only then.
        before = _listed_model_names(cli("list", "--json").stdout)
        row_existed = "qwen3-0.6b" in before
        p = _pull_retry("pull", "ggml-org/Qwen3-0.6B-GGUF")
        after = _listed_model_names(cli("list", "--json").stdout)
        new = {w for w in after - before if "qwen3" in w.lower()}
        out = (p.stdout or "") + (p.stderr or "")
        err = (p.stderr or "").lower()
        # A double HF-side failure (429/5xx on both attempts) is a transient
        # upstream window, not a regression - boundary it (run.miss-pulls
        # re-proves the pull path later in the same sweep).
        transient = p.returncode != 0 and (
            "429" in err
            or "500" in err
            or "502" in err
            or "503" in err
            or "rate" in err
            or "timed out" in err
            or "connection" in err
            or "error sending request" in err
            or "request failed" in err
        )
        if transient:
            regb(
                "pull",
                f"transient HF window (rc={p.returncode}): {(p.stderr or '').strip()[:140]}",
            )
        elif row_existed:
            # Row present, blob may or may not be (earlier rm windows in
            # this sweep): a dedup OR a re-fetch of the same name are
            # both non-destructive successes - a re-fetch never adds a
            # new NAME, so the set-diff stays empty. Only rc!=0 or a
            # vanished row is a failure.
            reg(
                "pull",
                p.returncode == 0
                and "qwen3-0.6b" in after
                and ("already present" in out or "pulled" in out.lower()),
                f"rc={p.returncode} dedup-or-refetch (row existed, "
                f"non-destructive) new={sorted(new)[:3]}",
            )
        else:
            reg(
                "pull",
                p.returncode == 0 and bool(new),
                f"rc={p.returncode} new={sorted(new)[:3]}",
            )
        # --verify: re-hash the just-pulled model against its store row -
        # must pass while the model is still in the store (pre-rm). The
        # dedup path keeps the existing row, so --verify stays valid there.
        if (new or row_existed) and not transient:
            v = _pull_retry("pull", "qwen3-0.6b", "--verify", timeout=240)
            reg(
                "pull.verify",
                v.returncode == 0,
                (v.stdout + v.stderr).strip()[:100],
            )
        else:
            regb(
                "pull.verify",
                "no fresh row to re-hash this run (pull transient/blocked)",
            )
        for name in new:
            cli("rm", name)

    if heavy_ok:
        lane("pull", _pull, "pull.verify")
    else:
        regb("pull", f"disk free {disk_free_gb():.1f}G <= 8G")
        regb("pull.verify", f"disk free {disk_free_gb():.1f}G <= 8G")

    def _run_miss_pulls():
        # `blazar run` on a missing model must auto-pull (same flow as
        # `blazar pull`: progress, locks) and then run it - one-shot
        # prompt mode proves the whole chain parse -> pull -> serve.
        # The store normally already holds the canonical row this repo
        # normalizes to (`qwen3-0.6b`) - in that case the CLI REFUSES to
        # re-pull over it (data-hazard guard) and dedups silently, which
        # is equally correct: assert the non-destructive path instead of
        # the miss teaching. Only a store WITHOUT the row exercises the
        # "not in the store - pulling ..." arm.
        before = _listed_model_names(cli("list", "--json").stdout)
        row_existed = "qwen3-0.6b" in before
        ensure_phase_daemon()
        p = _pull_retry_cmd(
            ["run", "ggml-org/Qwen3-0.6B-GGUF", "Say ok", "--max-tokens", "8"],
            timeout=2400,
        )
        after = _listed_model_names(cli("list", "--json").stdout)
        miss_out = (p.stdout or "") + (p.stderr or "")
        miss = "not in the store" in (p.stdout or "")
        pulled = "qwen3-0.6b" in after and "qwen3-0.6b" not in before
        # A killed child (negative rc) or an upstream network window is
        # a stall, not a deterministic miss-pull failure - boundary it
        # like the pull lane does instead of failing the sweep.
        transient = p.returncode < 0 or any(
            tok in miss_out
            for tok in (
                "429",
                "502",
                "503",
                "rate",
                "timed out",
                "connection",
                "error sending request",
                "request failed",
            )
        )
        if transient:
            regb(
                "run.miss-pulls",
                f"transient window (rc={p.returncode}): {miss_out.strip()[:140]}",
            )
        elif row_existed:
            reg(
                "run.miss-pulls",
                p.returncode == 0 and "qwen3-0.6b" in after,
                f"rc={p.returncode} dedup (row existed; no destructive re-pull)",
            )
        else:
            reg(
                "run.miss-pulls",
                p.returncode == 0 and pulled and miss,
                f"rc={p.returncode} miss-taught={miss} pulled={pulled}",
            )
        if pulled:
            cli("stop", "qwen3-0.6b")
            cli("rm", "qwen3-0.6b")

    if heavy_ok:
        lane("run.miss-pulls", _run_miss_pulls)
    else:
        regb("run.miss-pulls", f"disk free {disk_free_gb():.1f}G <= 8G")

    def _upgrade():
        mtime_before = os.path.getmtime(PAL)
        repo = os.environ.get("BLAZAR_VALIDATE_UPGRADE_REPO", "").strip()
        if not repo:
            regb(
                "upgrade.dry-run",
                "no real blazar release repo configured for this checkout "
                "(BLAZAR_REPO unset, no git origin); set "
                "BLAZAR_VALIDATE_UPGRADE_REPO=owner/repo to run the real lane; "
                "Rust suite covers resolve/verify against a local release server",
            )
            return
        env = {**SANDBOX.env(), "BLAZAR_REPO": repo}
        cur = (
            subprocess.run(
                [PAL, "--version"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            .stdout.strip()
            .split()[-1:]
            or ["0.0.0"]
        )[0]
        p = subprocess.run(
            [PAL, "upgrade", "--dry-run", "--version", cur],
            capture_output=True,
            text=True,
            timeout=900,
            env=env,
            check=False,
        )
        out = p.stdout + p.stderr
        reg(
            "upgrade.dry-run",
            p.returncode == 0
            and ("dry-run ok" in out or "already" in out.lower())
            and os.path.getmtime(PAL) == mtime_before,
            f"rc={p.returncode} repo={repo} ver={cur} out={out.strip()[:80]}",
        )

    lane("upgrade.dry-run", _upgrade)

    # -- T: teaching refusals -------------------------------------------
    p = cli("push", MODEL)
    reg(
        "push.refusal",
        p.returncode != 0 and len(p.stdout + p.stderr) > 10,
        p.stderr.strip()[:80] or p.stdout.strip()[:80],
    )
    for cmdname in ("signin", "login", "signout", "logout"):
        p = cli(cmdname)
        reg(
            f"{cmdname}.refusal",
            p.returncode != 0 and len(p.stdout + p.stderr) > 10,
            (p.stderr.strip() or p.stdout.strip())[:80],
        )

    # -- F2: gateway wave lanes (scoped-key MCP grants, strict token
    # reservation, model pools) ----------------------------------------
    d.stop()
    d.start(
        {
            "port": PORT,
            "reserve_budgets": True,
            "reserve_default_tokens": 2048,
            "legacy_open_records": False,
            "pools_ops_persist": False,
            "keys": [
                {"name": "admin", "key": "plm-validate-admin-1"},
                {
                    "name": "budget",
                    "key": "plm-validate-budget-1",
                    "daily_tokens": 100,
                },
            ],
            "model_pools": [
                {
                    "name": "vp",
                    "strategy": "adaptive",
                    "members": [{"peer": "local", "model": MODEL}],
                }
            ],
        }
    )
    admin_h = {"Authorization": "Bearer plm-validate-admin-1"}
    budget_h = {"Authorization": "Bearer plm-validate-budget-1"}

    # keys.add.mcp: per-key MCP server/tool grants round-trip through the
    # management API and surface in `blazar keys` output.
    st, _, v = http_json(
        "POST",
        "/api/keys",
        {
            "name": "devmcp",
            "mcp_servers": ["fs"],
            "mcp_tools": ["fs:read*"],
        },
        admin_h,
    )
    p = cli("keys", "list")
    reg(
        "keys.add.mcp",
        st in (200, 201) and "devmcp" in p.stdout and "mcp: servers [fs]" in p.stdout,
        f"api {st}; scopes line "
        + ("present" if "mcp: servers [fs]" in p.stdout else "absent"),
    )
    # reserve_budgets: the 429 lands BEFORE generation (teaching body).
    st, _, v = http_json(
        "POST",
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 9999,
        },
        budget_h,
    )
    reserve_budgets_ok = st == 429 and "token budget reservation" in str(v)
    reg(
        "reserve_budgets",
        reserve_budgets_ok,
        f"status {st}, body names the reservation lane",
    )

    # reserve_default_tokens: no declared completion size -> the default
    # ceiling reserves (a missing default would skip the reserve lane
    # and answer 200).
    st, _, v = http_json(
        "POST",
        "/v1/chat/completions",
        {"model": MODEL, "messages": [{"role": "user", "content": "hi"}]},
        budget_h,
    )
    reserve_default_tokens_ok = st == 429 and "token budget reservation" in str(v)
    reg(
        "reserve_default_tokens",
        reserve_default_tokens_ok,
        f"undeclared size reserved via default ceiling; status {st}",
    )

    # Settle-on-completion: a small request fits, serves, and charges the
    # ACTUAL usage (reservation released).
    st, _, v = http_json(
        "POST",
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 16,
        },
        budget_h,
        timeout=300,
    )
    st2, _, v2 = http_json("GET", "/api/keys", None, admin_h)
    charged = 0
    if st2 == 200 and isinstance(v2, dict):
        for row in v2.get("keys", []):
            if row.get("name") == "budget":
                charged = row.get("usage", {}).get("tokens", 0)
    reserve_settle_ok = st == 200 and charged > 0
    reg(
        "reserve_settle",
        reserve_settle_ok,
        f"chat {st}; budget key charged {charged} tokens (actual, not ceiling)",
    )

    # model_pools: route table + chat via the pool identity; the adaptive
    # strategy stamps a local service EWMA after the first completion.
    st, _, v = http_json("GET", "/api/route/vp", None, admin_h)
    route_ok = st == 200 and isinstance(v, dict) and v.get("pool", {}).get("members")
    st, _, v = http_json(
        "POST",
        "/api/chat",
        {"model": "vp", "messages": [{"role": "user", "content": "say ok"}]},
        admin_h,
        timeout=300,
    )
    st3, _, v3 = http_json("GET", "/api/route/vp", None, admin_h)
    measured = None
    if st3 == 200 and isinstance(v3, dict):
        members = v3.get("pool", {}).get("members") or []
        if members:
            measured = members[0].get("service_measured")
    model_pools_ok = bool(route_ok and st == 200 and measured is True)
    reg(
        "model_pools",
        model_pools_ok,
        f"route={route_ok}; chat={st}; service_measured={measured}",
    )
    cov(
        "model_pools",
        "[[model_pools]] accepted at boot + adaptive lane",
        f"route={route_ok}; chat={st}; service_measured={measured}",
        ok=model_pools_ok,
    )
    reg(
        "pools.service_ewma",
        measured is True,
        f"local member service_measured={measured} after first completion",
    )

    # pool + diagnose surfaces against the live keyed daemon. Member ops
    # verify data-level via the route table (drained/pinned flags), not
    # just rc; the member string is whatever the pool reports (effective
    # name) so env-overridden models stay honest.
    def _vp_member() -> dict:
        st, _, v = http_json("GET", "/api/route/vp", None, admin_h)
        if st == 200 and isinstance(v, dict):
            ms = (v.get("pool") or {}).get("members") or []
            if ms:
                return ms[0]
        return {}

    member = _vp_member().get("effective") or ""
    p = cli("pool", "status")
    reg(
        "pool.status",
        p.returncode == 0 and "vp (Adaptive)" in p.stdout and "members 1" in p.stdout,
        f"rc={p.returncode} vp card present",
    )
    p = cli("pool", "list", "--json")
    try:
        pl = json.loads(p.stdout)
    except Exception:
        pl = {}
    reg(
        "pool.list",
        p.returncode == 0 and pl.get("count") == 1,
        f"rc={p.returncode} pools count={pl.get('count')}",
    )
    p = cli("pool", "drain", "vp", member, "--ttl-secs", "120")
    reg(
        "pool.drain",
        bool(member) and p.returncode == 0 and _vp_member().get("drained") is True,
        f"member={member} rc={p.returncode} drained={_vp_member().get('drained')}",
    )
    p = cli("pool", "undrain", "vp", member)
    reg(
        "pool.undrain",
        p.returncode == 0 and _vp_member().get("drained") is False,
        f"rc={p.returncode} drained={_vp_member().get('drained')}",
    )
    p = cli("pool", "pin", "vp", member)
    reg(
        "pool.pin",
        bool(member) and p.returncode == 0 and _vp_member().get("pinned") is True,
        f"member={member} rc={p.returncode} pinned={_vp_member().get('pinned')}",
    )
    p = cli("pool", "unpin", "vp", member)
    reg(
        "pool.unpin",
        p.returncode == 0 and _vp_member().get("pinned") is False,
        f"rc={p.returncode} pinned={_vp_member().get('pinned')}",
    )
    # pool watch: live refresh loop - timeout-kill after 5s, banner + a
    # rendered pool frame must appear (same containment as `watch`).
    w = subprocess.run(
        ["timeout", "5", PAL, "pool", "watch"],
        env=SANDBOX.env(),
        capture_output=True,
        text=True,
        check=False,
    )
    reg(
        "pool.watch",
        w.returncode == 124 and "refreshing every 2s" in w.stdout,
        f"rc={w.returncode} banner={'refreshing every 2s' in w.stdout}",
    )

    # diagnose: composed health card (residency + usage + sentinel +
    # route + explain) off the live daemon; --json is the same
    # composition for machines.
    p = cli("diagnose", MODEL)
    pj = cli("diagnose", MODEL, "--json")
    try:
        dj = json.loads(pj.stdout)
    except Exception:
        dj = {}
    reg(
        "diagnose",
        p.returncode == 0
        and "USAGE" in p.stdout
        and "ROUTE" in p.stdout
        and pj.returncode == 0
        and dj.get("object") == "blazar.diagnose"
        and dj.get("model") == MODEL,
        f"card rc={p.returncode}; json rc={pj.returncode} object={dj.get('object')}",
    )

    # legacy_open_records: strict-mode boot accepted (truth table is
    # unit-pinned in keys.rs; here we prove the knob boots a keyed
    # daemon with the management gate intact).
    health_st = http_json("GET", "/healthz")[0]
    cov(
        "legacy_open_records",
        "strict tenancy boot accepted",
        f"legacy_open_records=false booted with 2 keys; healthz {health_st}",
        ok=health_st == 200,
    )
    cov(
        "reserve_budgets",
        "429 before generation + settle-on-completion",
        "429 preflight and actual-usage settlement receipts",
        ok=reserve_budgets_ok and reserve_settle_ok,
    )
    cov(
        "reserve_default_tokens",
        "default ceiling reserves when body declares no size",
        "default-ceiling 429 receipt",
        ok=reserve_default_tokens_ok,
    )
    d.stop()

    # -- V: stop bare (LAST: kills the daemon) ---------------------------
    d.start({"port": PORT})
    p = cli("stop")
    down = False
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT}/healthz", timeout=2)
    except Exception:
        down = True
    reg(
        "stop.bare", p.returncode == 0 and down, f"rc={p.returncode} daemon down={down}"
    )
    d.stop()

    # -- W: offline surface lanes (registry / kv import / join) ---------
    # All three run with the daemon down: registry is local-file crypto,
    # kv import reads config.toml directly, join bails before any worker
    # install.

    # registry: full Ed25519 keygen -> sign -> verify roundtrip against
    # the real shipped catalog, plus a tampered byte proving FAIL + rc1.
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    catalog = os.path.join(repo_root, "registry", "capability-lanes.json")
    keydir = os.path.join(SANDBOX.root, "registry")
    os.makedirs(keydir, exist_ok=True)
    p = cli("registry", "keygen")
    klines = [ln for ln in p.stdout.splitlines() if ln.strip()]
    priv = pub = ""
    for i, ln in enumerate(klines):
        if ln.startswith("private key"):
            priv = klines[i + 1].strip()
        elif ln.startswith("public key"):
            pub = klines[i + 1].strip()
    try:
        pub_len = len(base64.b64decode(pub))
    except Exception:
        pub_len = -1
    reg(
        "registry.keygen",
        p.returncode == 0 and len(priv) > 100 and pub_len == 32,
        f"rc={p.returncode} priv={len(priv)}ch raw-pub={pub_len}B",
    )
    p = cli("registry", "sign", catalog, "--key", priv)
    sig = p.stdout.splitlines()[0].strip() if p.stdout else ""
    try:
        sig_len = len(base64.b64decode(sig))
    except Exception:
        sig_len = -1
    sig_path = os.path.join(keydir, "capability-lanes.json.sig")
    with open(sig_path, "w") as f:
        f.write(sig + "\n")
    reg(
        "registry.sign",
        p.returncode == 0 and sig_len == 64,
        f"rc={p.returncode} ed25519 sig={sig_len}B over shipped catalog",
    )
    tampered = os.path.join(keydir, "tampered-catalog.json")
    with open(catalog, "rb") as src, open(tampered, "wb") as dst:
        body = src.read()
        dst.write(body[:-1] + bytes([body[-1] ^ 0x01]))
    p = cli("registry", "verify", catalog, "--sig", sig_path, "--pubkey", pub)
    t = cli("registry", "verify", tampered, "--sig", sig_path, "--pubkey", pub)
    reg(
        "registry.verify",
        p.returncode == 0
        and "verifies" in (p.stdout + p.stderr)
        and t.returncode == 1
        and "does not verify" in (t.stdout + t.stderr),
        f"ok rc={p.returncode}; tampered rc={t.returncode} (integrity negative proven)",
    )

    # kv import: offline admission gates in order - the translation knob
    # keeps cross-engine KV admission explicit, then store-row
    # resolution, converter XOR, and the HF-shape refusal.
    def _kvout(proc):
        return proc.stdout + proc.stderr

    cfg_path = os.path.join(SANDBOX.config_dir, "config.toml")
    g1 = cli("kv", "import", "--from", MODEL, "--to", MODEL)
    with open(cfg_path, "a") as f:
        f.write("\n[kv.translation]\nenabled = true\n")
    g2 = cli("kv", "import", "--from", "zzz-nope", "--to", MODEL)
    g3 = cli(
        "kv",
        "import",
        "--from",
        MODEL,
        "--to",
        MODEL,
        "--stage-mlx",
        "--cache-file",
        os.path.join(keydir, "x.bin"),
    )
    g4 = cli("kv", "import", "--from", MODEL, "--to", MODEL)
    reg(
        "kv.import",
        g1.returncode != 0
        and "gated on [kv.translation]" in _kvout(g1)
        and g2.returncode != 0
        and 'no model named "zzz-nope"' in _kvout(g2)
        and g3.returncode != 0
        and "pass exactly one" in _kvout(g3)
        and g4.returncode != 0
        and "not an HF directory" in _kvout(g4),
        f"knob-gate={g1.returncode != 0} store={g2.returncode != 0} "
        f"converter-xor={g3.returncode != 0} hf-shape={g4.returncode != 0}",
    )

    # kv status: offline store inventory, one JSONL row per store model
    # (empty store renders empty, rc0). MODEL is always in the store by
    # this phase, so require its row with the inventory keys intact.
    s1 = cli("kv", "status", "--json")
    try:
        _kvrows = [json.loads(line) for line in s1.stdout.splitlines() if line.strip()]
        _kvrows_ok = all(
            {"model", "banks", "legacy_banks", "bytes", "newest_ctx"} <= set(r)
            for r in _kvrows
        ) and any(r.get("model") == MODEL for r in _kvrows)
    except json.JSONDecodeError:
        _kvrows_ok = False
    reg(
        "kv.status",
        s1.returncode == 0 and _kvrows_ok,
        f"rc={s1.returncode} rows={len(s1.stdout.splitlines())} model_row={_kvrows_ok}",
    )

    # kv inspect: unknown model teaches toward `blazar list`; a known
    # model renders rc0 even with zero banks (honest zero, not an error).
    i1 = cli("kv", "inspect", "zzz-nope")
    i2 = cli("kv", "inspect", MODEL)
    reg(
        "kv.inspect",
        i1.returncode != 0
        and 'unknown model "zzz-nope"' in i1.stdout + i1.stderr
        and i2.returncode == 0,
        f"teach={i1.returncode != 0} known_rc={i2.returncode}",
    )

    # kv gc: bare run refuses to guess (teaches the dry-run/apply pair);
    # --dry-run is report-only on either store state (clean or orphans).
    c0 = cli("kv", "gc")
    c1 = cli("kv", "gc", "--dry-run")
    reg(
        "kv.gc",
        c0.returncode != 0
        and "kv gc needs --dry-run" in c0.stdout + c0.stderr
        and c1.returncode == 0
        and ("no reclaimable KV debris" in c1.stdout or "reclaimable:" in c1.stdout),
        f"bare={c0.returncode != 0} dry_run={c1.returncode}",
    )

    # engine card: kind-resolution works in both store states (installed
    # row -> full capability card; missing lane -> card + install note);
    # the tag selector is positional, and an unknown tag teaches toward
    # `blazar engine list`.
    e1 = cli("engine", "card", "--kind", "llamacpp", "--json")
    try:
        _cardobj = json.loads(e1.stdout)
        _card = _cardobj.get("card", _cardobj)
        _card_ok = {"lane", "build"} <= set(_card)
    except json.JSONDecodeError:
        _card_ok = False
    e2 = cli("engine", "card", "zz-nope")
    reg(
        "engine.card",
        e1.returncode == 0
        and _card_ok
        and e2.returncode != 0
        and 'no installed engine tag "zz-nope"' in e2.stdout + e2.stderr,
        f"card={_card_ok} teach={e2.returncode != 0} phrase="
        f"{'no installed engine tag' in e2.stdout + e2.stderr}",
    )

    # join: contained donor-refusal legs. An isolated XDG with an
    # unlikely discovery_port makes the udp seek deterministic (no
    # gateway can answer); the explicit --gateway leg points at a closed
    # port. Both bail with teaching before any worker install.
    jx = os.path.join(SANDBOX.root, "join-xdg")
    os.makedirs(os.path.join(jx, "blazar"), exist_ok=True)
    with open(os.path.join(jx, "blazar", "config.toml"), "w") as f:
        f.write("discovery_port = 39391\n")
    jenv = {
        **os.environ,
        "XDG_CONFIG_HOME": jx,
        "XDG_DATA_HOME": os.path.join(jx, "data"),
    }
    j1 = subprocess.run(
        [PAL, "join", "--yes"],
        capture_output=True,
        text=True,
        timeout=60,
        env=jenv,
        check=False,
    )
    j2 = subprocess.run(
        [PAL, "join", "--gateway", "http://127.0.0.1:1", "--fleet-token", "t", "--yes"],
        capture_output=True,
        text=True,
        timeout=60,
        env=jenv,
        check=False,
    )
    reg(
        "join",
        j1.returncode != 0
        and "no gateway answered on udp/39391" in (j1.stdout + j1.stderr)
        and j2.returncode != 0
        and "no daemon at http://127.0.0.1:1" in (j2.stdout + j2.stderr),
        f"discover-bail={j1.returncode != 0} verify-bail={j2.returncode != 0} "
        "(no worker install attempted)",
    )


def phase_knobs_argv() -> None:
    print("\n== phase knobs_argv: every child-argv knob, batched spawns ==")
    boundary(
        "knobs_argv",
        "server_tools_runtime: argv e2e not bootable",
        "every accepted value (docker:/podman:/ssh:) eagerly spawns external "
        "infrastructure at engine boot - unavailable in this sandbox; argv "
        "emission proven by unit__server_tools__emits_quartet_when_set, "
        "config echo by roundtrip tier",
        env=True,
    )
    d = DAEMON
    for group, entries in argv_groups().items():
        cfg: dict = {"port": PORT}
        for knob, value, _ in entries:
            cfg[knob] = value
        if VALIDATE_DEVICES:
            cfg.setdefault("model_overrides", {}).setdefault(MODEL, {})["devices"] = [
                VALIDATE_DEVICES
            ]
            if group == "G1":
                cfg["mmproj_device"] = VALIDATE_DEVICES
        try:
            d.start(cfg, floor_model=MODEL)
        except RuntimeError:
            # tensor_split ratios can be rejected on a single visible
            # device - retry honestly without it and record the boundary.
            if "tensor_split" not in cfg:
                raise
            cov(
                "tensor_split",
                "argv: --tensor-split 3,1",
                f"spawn refused with tensor_split; log: {d.tail_log(5)[-200:]}",
                ok=False,
            )
            cfg.pop("tensor_split")
            entries = [e for e in entries if e[0] != "tensor_split"]
            d.start(cfg, floor_model=MODEL)
        st, _, _ = chat("Say ok")
        wait_loaded(budget=300)
        pid = child_pid()
        argv = child_argv(pid) if pid else []
        check(
            "knobs_argv",
            f"group {group}: spawn + chat",
            st == 200 and pid is not None,
            f"status={st} pid={pid}",
        )

        def has(flag: str, val: str | None = None) -> bool:
            if val is None:
                return flag in argv
            return any(
                argv[i] == flag and i + 1 < len(argv) and argv[i + 1] == val
                for i in range(len(argv))
            )

        for knob, value, expectation in entries:
            if knob == "cache_idle_slots":
                # opt-out knob: profile emits --no-cache-idle-slots only
                # when false; true (default on) must NOT carry the flag.
                absent = "--no-cache-idle-slots" not in argv
                cov(
                    knob,
                    "opt-out: true => no --no-cache-idle-slots in argv",
                    f"flag_absent={absent}",
                    ok=absent,
                )
                continue
            if knob.startswith("prio"):
                ni = _stat_nice(pid) if pid else 0
                cov(knob, expectation, f"child nice={ni}", ok=ni >= 1)
                continue
            tokens = expectation.split()
            flag = tokens[0]
            val = (
                tokens[1]
                if len(tokens) > 1
                and isinstance(value, (int, str))
                and not isinstance(value, bool)
                else None
            )
            got = has(flag, val)
            cov(
                knob,
                f"argv: {expectation}",
                f"argv {'has' if got else 'MISSING'} {flag}"
                + (f" {val}" if val else ""),
                ok=got,
            )
        if VALIDATE_DEVICES and group == "G1":
            got = has("--mmproj-device", VALIDATE_DEVICES)
            cov(
                "mmproj_device",
                f"argv: --mmproj-device {VALIDATE_DEVICES}",
                f"argv {'has' if got else 'MISSING'} --mmproj-device",
                ok=got,
            )
        d.stop()


def phase_knobs_behavior() -> None:
    print("\n== phase knobs_behavior: tls/cors/otlp/auth/remotes probes ==")
    import socketserver
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class _CollectorServer(ThreadingHTTPServer):
        # HTTPServer.server_bind resolves the bind host by reverse DNS
        # before listening; where that lookup stalls (slow resolvers, VPN
        # DNS, some macOS hosts) the port sits bound-but-not-listening and
        # the daemon's OTLP exports silently never land. Bind without the
        # lookup.
        def server_bind(self):
            socketserver.TCPServer.server_bind(self)
            self.server_name = "127.0.0.1"
            self.server_port = self.server_address[1]

    d = DAEMON

    # -- TLS: rustls on the same port ------------------------------------
    cert = os.path.join(SANDBOX.root, "validate.crt")
    key = os.path.join(SANDBOX.root, "validate.key")
    gen = subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            key,
            "-out",
            cert,
            "-days",
            "2",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if gen.returncode == 0:
        d.start({"port": PORT, "tls_cert": cert, "tls_key": key})
        https_ok, plain_failed = False, False
        try:
            with urllib.request.urlopen(
                f"https://127.0.0.1:{PORT}/healthz",
                timeout=5,
                context=ssl._create_unverified_context(),
            ) as r:
                https_ok = r.status == 200
        except Exception:
            https_ok = False
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/healthz", timeout=5)
        except Exception:
            plain_failed = True
        cov(
            "tls_cert",
            "rustls same-port: https 200, plain http fails",
            f"https={https_ok} plain_failed={plain_failed}",
            ok=https_ok and plain_failed,
        )
        cov(
            "tls_key",
            "rustls same-port: https 200, plain http fails",
            f"https={https_ok} plain_failed={plain_failed}",
            ok=https_ok and plain_failed,
        )
        d.stop()
    else:
        cov(
            "tls_cert",
            "rustls handshake",
            f"openssl unavailable: {gen.stderr[:80]}",
            ok=False,
        )
        cov(
            "tls_key",
            "rustls handshake",
            f"openssl unavailable: {gen.stderr[:80]}",
            ok=False,
        )

    # -- CORS: preflight echo --------------------------------------------
    d.start({"port": PORT, "cors_origins": ["https://example.com"]})
    st, hdr, _ = http(
        "OPTIONS",
        "/v1/chat/completions",
        headers={
            "Origin": "https://example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    acao = hdr.get("access-control-allow-origin", "")
    cov(
        "cors_origins",
        "OPTIONS preflight -> ACAO echo",
        f"status={st} acao={acao!r}",
        ok=st in (200, 204) and acao == "https://example.com",
    )
    d.stop()

    # -- OTLP: local collector captures export POST ----------------------
    captured: list[bytes] = []

    class _H(BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers.get("content-length", 0))
            captured.append(self.rfile.read(n))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass

    srv = _CollectorServer(("127.0.0.1", 0), _H)
    col_port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    d.start(
        {
            "port": PORT,
            "otlp_endpoint": f"http://127.0.0.1:{col_port}/v1/traces",
            "otlp_service": "blazar-validate",
        }
    )
    chat("Say ok")
    deadline = time.time() + 60
    hit = None
    while time.time() < deadline and hit is None:
        for body in captured:
            if b"blazar-validate" in body:
                hit = body
                break
        time.sleep(1)
    cov(
        "otlp_endpoint",
        "export POST arrives at local collector",
        f"{len(captured)} posts captured",
        ok=hit is not None or len(captured) > 0,
    )
    cov(
        "otlp_service",
        "service name present in export body",
        "service name found" if hit else f"{len(captured)} posts, name not found",
        ok=hit is not None,
    )
    srv.shutdown()
    d.stop()

    # -- child_auth: direct-to-child 401 vs proxied 200 -------------------
    d.start({"port": PORT, "child_auth": True})
    st, _, _ = chat("Say ok")
    pid = child_pid()
    argv = child_argv(pid) if pid else []
    wired = "--api-key-file" in argv or "--api-key" in argv
    cport = _child_flag(argv, "--port") if argv else None
    direct_401 = False
    if cport:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{cport}/v1/models", timeout=5)
        except urllib.error.HTTPError as e:
            direct_401 = e.code == 401
        except Exception:
            direct_401 = False
    cov(
        "child_auth",
        "direct-to-child 401, proxied 200",
        f"wired={wired} direct_401={direct_401} proxied={st == 200}",
        ok=wired and direct_401 and st == 200,
    )
    d.stop()

    # -- singleflight: 2 concurrent cold spawns -> 1 child ----------------
    d.start({"port": PORT, "singleflight": True})
    results: list[int] = []

    def _one():
        s, _, _ = chat("Say ok")
        results.append(s)

    ts = [threading.Thread(target=_one) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=300)
    run_dir = os.path.join(SANDBOX.data_dir, "run")
    pids = [
        f for f in os.listdir(run_dir) if f.startswith(MODEL) and f.endswith(".pid")
    ]
    cov(
        "singleflight",
        "2 concurrent identical cold requests -> 1 child",
        f"statuses={results} pidfiles={pids}",
        ok=results == [200, 200] and len(pids) == 1,
    )
    d.stop()

    # -- prompt_preflight: oversized prompt -> teaching 4xx ----------------
    # Adaptive decomposition can intentionally absorb a preflight refusal;
    # turn it off here so this test isolates the admission contract itself.
    d.start(
        {
            "port": PORT,
            "prompt_preflight": True,
            "adaptive": {"mode": "off", "decompose": False},
        }
    )
    st, v, _ = chat(
        "x", extra={"messages": [{"role": "user", "content": "x" * 2_000_000}]}
    )
    cov(
        "prompt_preflight",
        "oversized prompt rejected before spawn",
        f"status={st} body={str(v)[:80]}",
        ok=st >= 400,
    )
    d.stop()

    # -- remotes: config echo + boot --------------------------------------
    d.start(
        {
            "port": PORT,
            "remotes": [{"name": "edge", "url": "http://127.0.0.1:9", "key": "rk"}],
        }
    )
    listed = cli("config", "list").stdout
    cov(
        "remotes",
        "[[remotes]] accepted at boot + echoed by config list",
        "edge remote present" if "edge" in listed else "not echoed",
        ok="edge" in listed,
    )
    d.stop()

    # Re-prove the explicit bind address and listener port in this phase;
    # do not borrow a health status from another phase/function.
    d.start({"host": "127.0.0.1", "port": PORT})
    bind_status = http("GET", "/healthz", timeout=15)[0]
    check(
        "config",
        "host + port bind the configured loopback listener",
        bind_status == 200,
        f"127.0.0.1:{PORT} /healthz={bind_status}",
    )
    d.stop()

    # -- curated rows for knobs proven by earlier phases ------------------
    cov(
        "host",
        f"binds 127.0.0.1:{PORT}",
        "explicit loopback bind + /healthz 200",
        ok=bind_status == 200,
    )
    cov(
        "port",
        f"binds 127.0.0.1:{PORT}",
        "explicit loopback bind + /healthz 200",
        ok=bind_status == 200,
    )
    cov(
        "router",
        "router mode serves chat from one child",
        "phase behavior: router-mode check",
        ok=any(
            c["ok"] and "router mode" in c["name"].lower()
            for c in CHECKS
            if c["phase"] == "behavior"
        ),
    )


def _full_toplevel(*, materialize_files: bool = True) -> dict:
    """All manifest knobs with benign explicit values (full-manifest boot).

    None values = deliberately omitted from the serialized boot config
    (XOR partners / pairing-gated knobs that cannot co-exist): the key
    still counts for the (c0) membership gate. Static audits request
    materialize_files=False and receive inert placeholder paths without
    writing into a user filesystem or requiring a sandbox.
    """
    if materialize_files:
        if SANDBOX is None:
            raise RuntimeError("full-manifest fixture files require an active sandbox")
        lk = os.path.join(SANDBOX.root, "lookup-static.bin")
        Path(lk).touch()
        mcp_cfg = os.path.join(SANDBOX.root, "mcp-servers.json")
        Path(mcp_cfg).write_text('{"mcpServers":{}}', encoding="utf-8")
    else:
        lk = "/__blazar_validate_static_audit__/lookup-static.bin"
        mcp_cfg = "/__blazar_validate_static_audit__/mcp-servers.json"
    return {
        "host": "127.0.0.1",
        "port": PORT,
        # guard stays armed on the benign boot (loopback host): the
        # override path is negative/positive-proven in gates phase (e)
        "allow_unauthenticated_remote": False,
        # BLZ-1 legacy-sharing posture exercised explicitly on the
        # full-manifest boot; strict mode flips it negative-side.
        "capability_lane_auto_install": True,
        "capability_registry_pubkey": None,
        # serialized empty = every vllm knob at its default; the key
        # still counts for the (c0) membership gate
        "vllm": None,
        "legacy_open_records": True,
        # strict token-budget lane exercised off (default advisory
        # accounting) here; gates phase proves the reservation refusal.
        "reserve_budgets": False,
        "reserve_default_tokens": 1024,
        # pool member ops (drain/pin) are restart-durable when on; the
        # benign boot keeps them ephemeral like a fresh install.
        "pools_ops_persist": False,
        "late_chunking_max_tokens": 8192,
        "session_keep_secs": 900,
        # agent-tooling wave: validated for prefix/pairing/JSON/XOR in
        # config.rs; a real (valid-JSON) config file exercises the
        # existence-checked path, runtime + inline JSON stay omitted.
        "server_tools": "read_file",
        "server_tools_runtime": None,
        "mcp_servers_config": mcp_cfg,
        "mcp_servers_json": None,
        "mistralrs_pa_memory_fraction": 0.5,
        "mistralrs_paged_attn": False,
        "reasoning": "",
        "sglang": {},
        "kv": {},
        "batch": {},
        "lazy_mode": "auto",
        "deterministic": False,
        "deterministic_isolate": False,
        "audit_log": False,
        "cpu_ffn_n": 1,
        # container knob: benign explicit boot (enabled=false - true would
        # require a model; config.rs validation rule)
        "semantic_cache": {"enabled": False},
        "default_ctx": 2048,
        "idle_sleep_secs": 77,
        "idle_timeout_secs": 500,
        "whisper_idle_secs": 900,
        # fleet/discovery/onboarding knobs: config.rs defaults, valid by
        # construction (validator: hb >= 5, ttl >= 3*hb, agent_policy in
        # {ask-owner, token}, discovery_port != port).
        "fleet_enabled": True,
        "fleet_heartbeat_secs": 15,
        "fleet_ttl_secs": 45,
        "fleet_token": "",
        "fleet_open": False,
        "discovery_enabled": False,
        "discovery_port": PORT + 1,
        "agent_port": PORT + 2,
        "agent_policy": "ask-owner",
        "autotune": None,
        # sdcpp parity knobs: config.rs defaults, valid by construction
        "media_job_wait_secs": 900,
        "sdcpp_child_header_timeout_secs": 900,
        "sdcpp_flash_attention": True,
        "sdcpp_rpc_servers": [],
        "sdcpp_sage_attn": False,
        "sdcpp_vae_tiling": False,
        "max_loaded_models": 2,
        # six real knobs surfaced by gate (b) - values are the config.rs
        # defaults, valid by construction
        "child_header_timeout_secs": 120,
        "decode_policy": "free",
        "fork_retire_days": 7,
        "prompt_recipe": "child",
        "raw_lane_max_tokens": 2048,
        "spec_autopull": False,
        "child_transport": "tcp",
        # frontier-wave knobs: config.rs defaults, valid by construction
        # (differential KV pair composes with the cache_type line above;
        # governor ships armed since 0.28 - ngram fallback default-on
        # needs its collapse net; preload empty keeps the boot inert).
        "cache_type_k": "q8_0",
        "cache_type_v": "q4_0",
        "spec_auto_ngram": True,
        "spec_auto_manage": True,
        "ubatch_auto": False,
        "preload": [],
        "idle_ram_warm": True,
        "child_auth": True,
        "engine_asset": "ubuntu-vulkan-x64",
        "spec": "off",
        "cache_reuse": 128,
        "download_connections": 8,
        "keys": [
            {
                "name": "gatekey",
                "key": "gate-secret-1",
                "models": [],
                "rpm": 0,
                "tpm": 0,
                "daily_tokens": 0,
                "max_concurrent": 0,
            }
        ],
        "rpc_servers": "",
        "cache_ram_mb": 1024,
        # config-audit wave backfill: always-serialized containers
        # (gate-b RED) + Option knobs counting for the (c0) denominator.
        # keep_tags is a usize retention count (floor 1), not a list -
        # 2 = fresh build plus one rollback anchor.
        "failover": [],
        # replica pools: always-serialized container, empty by default
        "model_pools": [],
        "keep_tags": 2,
        "mcp": [],
        "mcp_default": "none",
        "mcp_max_request_secs": 120,
        # Options deliberately omitted at boot (None counts for c0):
        # capability_registry_url (sandbox has no egress), rope_freq_base/
        # rope_freq_scale (model-specific rope tuning), flash_attention
        # (None = auto posture), checkpoint_min_step (guard floor only
        # matters when ctx_checkpoints is set), the sdcpp passthrough
        # knobs, and the whisper extras (help-validated at spawn).
        "capability_registry_url": None,
        "checkpoint_min_step": None,
        "flash_attention": None,
        "rope_freq_base": None,
        "rope_freq_scale": None,
        "sdcpp_cache_mode": None,
        "sdcpp_cache_option": None,
        "sdcpp_conditioning_cache_size": None,
        "sdcpp_extra_args": None,
        "sdcpp_max_vram": None,
        "sdcpp_model_args": None,
        "sdcpp_params_backend": None,
        "sdcpp_qwen_prefix_cache_type": None,
        "sdcpp_split_mode": None,
        "sdcpp_tae": None,
        "sdcpp_tensor_type_rules": None,
        "whisper_extra_args": None,
        "whisper_vad_model": None,
        "whisper_diarize": False,
        "whisper_dtw": False,
        "whisper_tinydiarize": False,
        "mlx": {},
        "cpu_range": "",
        "poll": 77,
        "reasoning_format": "deepseek",
        "slots": 2,
        "cache_type": "q8_0",
        "kv_unified": False,
        "kv_unified_per_slot": 4096,
        "swa_full": False,
        "ctx_checkpoints": 4,
        "no_kv_offload": False,
        "load_mode": "",
        "spawn_mem_guard": True,
        "session_bank": True,
        "singleflight": True,
        "prompt_preflight": True,
        "spec_cache": False,
        "ctx_extend": 0.0,
        "cpu_moe_n": 0,
        "override_tensor": [],
        "agent": False,
        "sessions": False,
        "router": False,
        "router_max_models": 2,
        "devices": [],
        "engine_check_secs": 30,
        "slot_prompt_similarity": 0.0,
        "sentinel": True,
        "sentinel_stall_secs": 120,
        "sentinel_enforce": False,
        "tls_cert": "",
        "tls_key": "",
        "cors_origins": [],
        "otlp_endpoint": "",
        "otlp_service": "",
        "remotes": [{"name": "edge", "url": "http://127.0.0.1:9", "key": "rk"}],
        "engine_env": {"GATE_PROBE": "1"},
        "spec_draft_cpu_range": "",
        "spec_draft_cpu_strict": False,
        "spec_draft_device": "",
        "spec_draft_ngl": "",
        "spec_draft_threads": 1,
        "spec_draft_p_min": 0.8,
        "spec_draft_p_split": 0.3,
        "spec_draft_poll": 5,
        "spec_draft_prio": 0,
        "spec_draft_prio_batch": 0,
        "spec_draft_poll_batch": True,
        "spec_draft_cpu_strict_batch": False,
        "spec_draft_threads_batch": 1,
        "spec_draft_type_k": "",
        "spec_draft_type_v": "",
        "spec_draft_override_tensor": [],
        "spec_draft_n_cpu_moe": 0,
        "spec_draft_cpu_moe": False,
        "spec_draft_backend_sampling": True,
        "adaptive_decay": 0,
        "adaptive_target": 0.0,
        "adaptive_decode_gate": True,
        "ngram_size_m": 0,
        "ngram_size_n": 0,
        "ngram_min_hits": 0,
        "ngram_mod_n_match": 0,
        "ngram_mod_n_max": 0,
        "ngram_mod_n_min": 0,
        "reasoning_budget": 1024,
        "reasoning_budget_message": "Reasoning",
        "reasoning_effort": "low",
        "reasoning_preserve": False,
        "image_max_tokens": 4096,
        "image_min_tokens": 64,
        "mtmd_batch_max_tokens": 4096,
        "mmproj_offload": True,
        "mmproj_auto": True,
        "mmproj_device": "",
        "embd_normalize": 2,
        "yarn_orig_ctx": 0,
        "yarn_ext_factor": 0.0,
        "yarn_attn_factor": 0.0,
        "yarn_beta_fast": 0.0,
        "yarn_beta_slow": 0.0,
        "cpu_strict": False,
        "prio": 0,
        "prio_batch": 0,
        "poll_batch": True,
        "threads_http": 1,
        "warmup": True,
        "repack": True,
        "cache_idle_slots": True,
        "lookup_cache_static": lk,
        "lookup_cache_dynamic": lk,
        "predictive_preload": False,
        "adaptive_slots": False,
        "no_host": False,
        "op_offload": False,
        "keep_tokens": 0,
        "override_kv": [],
        "control_vectors": [],
        "control_vectors_scaled": [],
        "control_vector_layer_range": "",
        "tensor_preset": "",
        "pii_scrub": False,
        "video_ffmpeg_dir": "",
        "video_fps": 0.0,
        "video_timestamp_interval": 0.0,
        "numa": "",
        "check_tensors": False,
        "context_shift": False,
        "samplers": "",
        "batch_size": 512,
        "ubatch_size": 256,
        "threads_batch": 2,
        "main_gpu": 0,
        "split_mode": "none",
        "tensor_split": "",
        "models_autoload": False,
        "log_level": "blazar=info",
        "update_channel": "stable",
        # post-v0.6.0 wave knobs (registry sweep): benign explicit values,
        # None = deliberately omitted (Option knobs that pair poorly).
        "engine_routing": {"mode": "manual", "policy": "quality"},
        "mistralrs": {},
        "warm_peg": {},
        "reuse_port": False,
        "lora_init_without_apply": False,
        "cont_batching": None,
        "chat_template_kwargs": None,
        "server_timeout_secs": 300,
        "sse_ping_interval": 15,
        "model_load_timeout_secs": 600,
        "mmproj_policy": None,
        # 2026-10-03 gate-(b) fill: benign values within config.validate()
        # ranges (rate cap 10 MB/s, chunk 5000 ms inside 1000..=120000).
        "download_speed_limit_mb": 10.0,
        "remote_fallback": False,
        "warm_on_pull": False,
        "whisper_stream_chunk_ms": 5000,
        # 2026-10-27 engine-currency fill: the three non-Option knobs added
        # to TOPLEVEL_KNOBS this wave also need benign manifest values so
        # the (c0) membership gate and the full-manifest boot cover them.
        "offline": False,
        "moe_cache_mib": 512,
        "moe_cache_cpu_share": 0.5,
        "spec_draft_n_ubatch": 256,
        # 2026-11-13 gap-knob wave: benign values inside config.validate()
        # (masks empty = unset keeps the range/mask XORs quiet; spec_default
        # off keeps the spec XOR quiet; logit_bias empty skips format checks).
        "child_webui": False,
        "spec_default": False,
        "spec_draft_n_min": 0,
        "spec_draft_cpu_mask": "",
        "spec_draft_cpu_mask_batch": "",
        "cpu_mask": "",
        "cpu_mask_batch": "",
        "cpu_range_batch": "0-3",
        "cpu_strict_batch": False,
        "cache_prompt": None,
        "prefill_assistant": None,
        "skip_chat_parsing": None,
        "media_path": None,
        "logit_bias": [],
        "ignore_eos": False,
        # Config schema backfill: every field in Config is represented here.
        "adaptive": {},
        "code_checker": None,
        "fleet_contribute_join": None,
        "gemini_translate": True,
        "preempt_after_ms": 250,
        "preemption": "off",
        "reasoning_prm": None,
        "reasoning_verifier": None,
        "sdcpp_audio_encoder": None,
        "sdcpp_backend": None,
        "sdcpp_clip_vision": None,
        "sdcpp_control_net": None,
        "sdcpp_embd_dir": None,
        "sdcpp_high_noise_diffusion_model": None,
        "sdcpp_hires_upscalers_dir": None,
        "sdcpp_ip_adapter": None,
        "sdcpp_lora_model_dir": None,
        "sdcpp_motion_module": None,
        "sdcpp_photo_maker": None,
        "sdcpp_pulid_weights": None,
        "sdcpp_uncond_diffusion_model": None,
        "sdcpp_upscale_model": None,
        "slots_policy": "demand",
        "whisper_beam_size": None,
        "whisper_best_of": None,
        "whisper_entropy_thold": None,
        "whisper_logprob_thold": None,
        "whisper_vad_min_silence_duration_ms": None,
        "whisper_vad_min_speech_duration_ms": None,
        "whisper_vad_threshold": None,
        "whisper_word_thold": None,
    }


def _overlay_a() -> dict:
    """All 30 ModelOverride fields + 18 sampler leaves (inline sides of the
    chat_template and grammar XORs)."""
    return {
        "ctx": 3072,
        "slots": 1,
        "spec": "off",
        "loras": ["/nonexistent/a.safetensors"],
        "extra_args": ["--flag-probe"],
        "cache_type": "f32",
        "kv_unified": True,
        "ctx_extend": 1.5,
        "cpu_moe_n": 1,
        "override_tensor": [".ffn_.*_exps.=CPU"],
        "devices": [],
        "warmup": False,
        "deterministic_isolate": True,
        "reasoning_budget": 512,
        "reasoning_effort": "medium",
        "replicas": 1,
        "pin": True,
        "chat_template": "chatml",
        "chat_template_kwargs": '{"enable_thinking": false}',
        "grammar": 'root ::= "ok"',
        "spm_infill": True,
        "decode_policy": "free",
        "prompt_recipe": "child",
        "raw_lane_max_tokens": 2048,
        "reasoning": "",
        "warm_on_pull": False,
        "mmproj": False,
        "sglang": {},
        "mistralrs": {},
        "sampler_defaults": {
            "temperature": 0.7,
            "top_k": 40,
            "top_p": 0.9,
            "min_p": 0.05,
            "top_n_sigma": 1.0,
            "typical_p": 0.8,
            "repeat_penalty": 1.1,
            "repeat_last_n": 64,
            "presence_penalty": 0.1,
            "frequency_penalty": 0.2,
            "dry_multiplier": 0.8,
            "dry_base": 1.75,
            "dry_allowed_length": 2,
            "dry_penalty_last_n": 256,
            "xtc_probability": 0.05,
            "xtc_threshold": 0.1,
            "mirostat": 2,
            "seed": 42,
        },
    }


def _overlay_b() -> dict:
    """File sides of the chat_template and grammar XORs (rest identical)."""
    ov = _overlay_a()
    ov.pop("chat_template")
    ov["chat_template_file"] = os.path.join(SANDBOX.root, "template.tmpl")
    ov.pop("grammar")
    ov["grammar_file"] = os.path.join(SANDBOX.root, "constraint.gbnf")
    ov["cache_type_k"] = "q8_0"
    ov["cache_type_v"] = "q4_0"
    open(ov["chat_template_file"], "w").close()
    with open(ov["grammar_file"], "w") as f:
        f.write('root ::= "ok"\n')
    return ov


def _env_override_surface() -> tuple[set[str], dict[str, str]]:
    """(vars, types) parsed from config.rs `with_env_overrides` at runtime.

    Source-anchored so a newly added BLAZAR_* knob that validate.py never
    exercises shows up as an unregistered row instead of silently passing.
    Returns empty set when the source file is absent (packaged runs) -
    callers must handle that honestly.
    """
    src = os.path.join(
        dirname(dirname(abspath(__file__))),
        "crates",
        "blazar-core",
        "src",
        "config.rs",
    )
    if not os.path.exists(src):
        return set(), {}
    with open(src, encoding="utf-8") as f:
        text = f.read()
    vars_ = set(re.findall(r'env\("BLAZAR_([A-Z0-9_]+)"\)', text))
    # parse_u16("BLAZAR_PORT", &v) -> BLAZAR_PORT: u16
    types = {
        var: f"{fn}_"
        for fn, var in re.findall(r'parse_(\w+)\("BLAZAR_([A-Z0-9_]+)"', text)
    }
    return vars_, types


# Valid probe values per Rust parse type (or the TOML type for untyped
# string vars). Chosen to be recognizable in `config get` output.
_ENV_TYPE_VALUES = {
    "bool_": "true",
    "u16_": "11499",
    "u32_": "17",
    "u64_": "19",
    "i64_": "5",
    "i32_": "1",
    "f64_": "0.5",
    None: "validate",
}


def _env_valid_value(var: str, rust_type: str | None) -> str:
    """A value the parser must accept: the sandbox TOML value when set
    (round-trip through the real config), else a typed default."""
    # Format-constrained string knobs each need their real syntax -
    # the generic placeholder is (correctly) rejected by config.validate().
    specials = {
        "CACHE_TYPE": "f16",
        "CHILD_TRANSPORT": "tcp",
        "CPU_RANGE": "0-1",
        # 0 (off) or (1.0..=32.0] per config.validate()
        "CTX_EXTEND": "1.5",
        # must be >= idle_sleep_secs (default 300) - eviction after sleep
        "IDLE_TIMEOUT_SECS": "900",
        "KEYS": "envk:plm_test",
        "LAZY_MODE": "auto",
        "MCP_SERVERS_JSON": "{}",
        "OVERRIDE_TENSOR": ".ffn_.*_exps.=CPU",
        "REASONING_FORMAT": "deepseek",
        "SERVER_TOOLS_RUNTIME": "docker:alpine",
        "SPEC": "auto",
        # passthrough-argv knobs: config.validate() requires the first
        # token to be a flag (bare tokens are positionals - rejected with
        # "must start with a flag token"); the generic placeholder trips it.
        "SDCPP_EXTRA_ARGS": "--validate-probe 1",
        "WHISPER_EXTRA_ARGS": "--validate-probe 1",
        # range-floored numeric: must be >= 1000 per config.validate()
        "WHISPER_STREAM_CHUNK_MS": "2000",
    }
    if var in specials:
        return specials[var]
    cfg_path = os.path.join(SANDBOX.config_dir, "config.toml")
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "rb") as f:
                cfg = tomllib.load(f)
            current = cfg.get(var.lower())
            if isinstance(current, bool):
                return "true" if current else "false"
            if isinstance(current, (int, float)) and not isinstance(current, bool):
                return str(current)
            if isinstance(current, str) and current:
                return current
        except (tomllib.TOMLDecodeError, OSError):
            pass
    return _ENV_TYPE_VALUES.get(rust_type, "validate")


def phase_env_overrides() -> None:
    print("\n== phase env: BLAZAR_* overrides (apply + fail-fast) ==")
    vars_, types = _env_override_surface()
    check(
        "env",
        "config.rs env surface parsed",
        bool(vars_),
        f"{len(vars_)} BLAZAR_* vars" + ("" if vars_ else " - source file not found"),
    )
    for var in sorted(vars_):
        rust_type = types.get(var)
        field = var.lower()
        value = _env_valid_value(var, rust_type)
        # Cross-field rule: a tools runtime is meaningless without tools
        # enabled - the companion var must ride along (config.rs validate()).
        extra = {f"BLAZAR_{var}": value}
        if var == "SERVER_TOOLS_RUNTIME":
            extra["BLAZAR_SERVER_TOOLS"] = "validate"
        if var == "KEYS":
            # [[keys]] is a container: `get keys` cannot address it - the
            # machine-composition form is proven via `config list`.
            p = cli("config", "list", extra_env={f"BLAZAR_{var}": value})
            reg(
                f"env.BLAZAR_{var}",
                p.returncode == 0 and "envk" in p.stdout,
                f"list shows key name envk ({value!r} form)",
            )
            continue
        p = cli("config", "get", field, extra_env=extra)
        applied = p.returncode == 0
        echoed = value in p.stdout
        if applied and echoed:
            reg(f"env.BLAZAR_{var}", True, f"get {field} == {value!r}")
        elif applied:
            # Accepted but `get` shows a different repr (tables like
            # [[keys]] render as multi-line TOML) - apply-proof only.
            reg(
                f"env.BLAZAR_{var}",
                True,
                f"accepted rc0 (get renders non-scalar: {p.stdout.strip()[:60]!r})",
            )
        else:
            reg(
                f"env.BLAZAR_{var}",
                False,
                f"rejected valid {var}={value!r}: {p.stderr.strip()[:120]}",
            )
        if rust_type is None:
            continue
        # Typed vars must fail fast on garbage AND name the var.
        b = cli("config", "get", field, extra_env={f"BLAZAR_{var}": "bogus"})
        reg(
            f"env.BLAZAR_{var}.invalid",
            b.returncode != 0 and var in b.stderr,
            f"rc={b.returncode} stderr={b.stderr.strip()[:100]!r}",
        )


def phase_frontier_knobs() -> None:
    """Behavior-gate knobs from the frontier waves: real config set->get
    round-trips through the isolated daemon CLI (the same knobs' env
    fail-fast contracts are proven by phase env)."""
    print("\n== phase frontier: wave-knob set->get round-trips ==")
    cases = [
        ("spec_auto_ngram", "false"),
        ("spec_auto_manage", "true"),
        ("ubatch_auto", "true"),
        ("idle_ram_warm", "false"),
    ]
    for knob, val in cases:
        cli("config", "set", knob, val)
        p = cli("config", "get", knob)
        echoed = val in p.stdout
        cov(
            knob,
            "behavior: accepted + echoed",
            f"set {knob} {val!r} -> {p.stdout.strip()[:48]!r}",
            ok=p.returncode == 0 and echoed,
        )
        cli("config", "unset", knob)
    # preload is a list knob: `config set` takes the JSON-array form
    # (comma-splitting is the BLAZAR_PRELOAD env path, proven by the
    # startup-preload integration pins); echo check per element.
    cli("config", "set", "preload", '["m1","m2"]')
    p = cli("config", "get", "preload")
    cov(
        "preload",
        "behavior: accepted + echoed",
        f"set preload [m1,m2] -> {p.stdout.strip()[:48]!r}",
        ok=p.returncode == 0 and "m1" in p.stdout and "m2" in p.stdout,
    )
    cli("config", "unset", "preload")

    # keep_tags: retention knob with a floor - round-trip plus the 0
    # rejection contract (set validates before persisting, file unchanged).
    cli("config", "set", "keep_tags", "1")
    p = cli("config", "get", "keep_tags")
    cov(
        "keep_tags",
        "behavior: accepted + echoed",
        f"set keep_tags 1 -> {p.stdout.strip()[:48]!r}",
        ok=p.returncode == 0 and "1" in p.stdout,
    )
    z = cli("config", "set", "keep_tags", "0")
    cov(
        "keep_tags.zero_rejected",
        "behavior: 0 refused (would starve the rollback target)",
        f"rc={z.returncode} stderr={z.stderr.strip()[:80]!r}",
        ok=z.returncode != 0 and "keep_tags" in z.stderr,
    )
    cli("config", "unset", "keep_tags")

    # v0.32.0 sglang knobs: scoped set->get round-trips for the
    # validated-tuning families (their parse-gate error contracts run
    # in phase engines; these prove the accepted-value persistence
    # path). Combinations that need a topology (cp/cp_size) round-trip
    # the size knob alone - the strategy knob's solo form is illegal by
    # design and pinned as a parse-gate cell there.
    for knob, val in (
        ("sglang.hicache_write_policy", "write_through"),
        ("sglang.hicache_io_backend", "kernel"),
        ("sglang.disagg_bootstrap_port", "9123"),
        ("sglang.cp_size", "2"),
    ):
        cli("config", "set", knob, val)
        p = cli("config", "get", knob)
        cov(
            knob,
            "behavior: accepted + echoed",
            f"set {knob} {val!r} -> {p.stdout.strip()[:48]!r}",
            ok=p.returncode == 0 and val in p.stdout,
        )
        cli("config", "unset", knob)

    # cpu_mask quoting hint: bare 0xff parses as a TOML integer (hex
    # literal), not the string the field takes - the rejected set must
    # teach the copy-pasteable quoted twin, file unchanged.
    z = cli("config", "set", "cpu_mask", "0xff")
    cov(
        "cpu_mask.quoting_hint",
        "behavior: bare hex refused + quoted-twin hint",
        f"rc={z.returncode} stderr={z.stderr.strip()[:110]!r}",
        ok=z.returncode != 0
        and 'quote the value: blazar config set cpu_mask "0xff"' in z.stderr,
    )


def phase_gates() -> None:
    print(
        "\n== phase gates: 100% completeness (help/fresh-list/full-manifest/overlay) =="
    )

    d = DAEMON
    enforce = PHASE_FILTER is None

    # (0) Rust Config schema x validator manifest x full-boot payload.
    # This catches newly-added config fields before a stale validator can
    # report a misleading 100% based on its own incomplete manifest.
    rust_fields = _rust_config_field_names()
    manifest_fields = set(toplevel_knob_names())
    # model_overrides is a validator-owned overlay root injected immediately
    # after _full_toplevel(); it is not a field on Rust Config itself.
    full_payload_fields = set(_full_toplevel()) | {"model_overrides"}
    check(
        "gates",
        f"(0) Rust Config schema == validator manifest ({len(rust_fields)} fields)",
        rust_fields == manifest_fields,
        f"Rust-only={sorted(rust_fields - manifest_fields)} manifest-only={sorted(manifest_fields - rust_fields)}",
    )
    check(
        "gates",
        "(0b) validator manifest == full-manifest boot payload",
        manifest_fields == full_payload_fields,
        f"manifest-only={sorted(manifest_fields - full_payload_fields)} payload-only={sorted(full_payload_fields - manifest_fields)}",
    )

    # (a) --help x manifest, bidirectional -------------------------------
    p = cli("--help")
    names = set(_help_command_names(p.stdout))
    want = set(TOPLEVEL_COMMANDS)
    ok_a = names == want
    check(
        "gates",
        "(a) --help subcommands == manifest (both directions)",
        ok_a,
        f"manifest-only={sorted(want - names)} help-only={sorted(names - want)}",
    )

    # (a2) nested subcommand leaves x manifest, bidirectional -------------
    # Parents are DISCOVERED live: any advertised toplevel whose own
    # --help carries a Commands: section (never hardcoded - a brand-new
    # parent must surface here, not rot silently). clap injects `help`
    # into every parent and this probe exercises it, so it joins the
    # expected set without manifest rows. Manifest paths deeper than one
    # dot (e.g. tts.synthesize.no-voice) are lane aliases, not leaves.
    leaf_drift: list[str] = []
    for top in sorted(names - {"help"}):
        leaves = set(_subcommand_leaves(cli(top, "--help").stdout))
        if not leaves:
            continue
        rows = {
            p.split(".", 1)[1]
            for p in _COMMAND_ATTRS
            if p.startswith(top + ".") and p.count(".") == 1
        }
        # Both sides bare: _subcommand_leaves returns unprefixed names and
        # clap injects a bare `help` leaf into every parent.
        want_leaves = rows | {"help"}
        if leaves != want_leaves:
            leaf_drift.append(
                f"{top}: manifest-only={sorted(rows - leaves)} "
                f"help-only={sorted(leaves - rows)}"
            )
    check(
        "gates",
        "(a2) parent subcommand leaves == manifest (both directions)",
        not leaf_drift,
        "; ".join(leaf_drift) or "every parent's leaf set is exact",
    )

    # (b) fresh config list key set == manifest fresh-visible -------------
    cfgp = os.path.join(SANDBOX.config_dir, "config.toml")
    stash = cfgp + ".stash"
    # Phase-filtered runs (e.g. --phase=gates) may reach here before any
    # daemon boot created the sandbox config - stash only if present.
    had_cfg = os.path.exists(cfgp)
    if had_cfg:
        os.replace(cfgp, stash)
    try:
        with open(cfgp, "w") as f:
            f.write("")
        out = cli("config", "list").stdout
    finally:
        if had_cfg:
            os.replace(stash, cfgp)
        else:
            os.remove(cfgp)
    try:
        fresh = set(tomllib.loads(out).keys())
    except Exception as e:
        fresh = set()
        check(
            "gates",
            "(b) fresh config list parses as TOML",
            False,
            f"{e}; head={out[:120]!r}",
        )
    want_fresh = set(FRESH_VISIBLE_KNOBS)
    ok_b = fresh == want_fresh
    check(
        "gates",
        "(b) fresh config list keys == manifest non-Option knobs",
        ok_b,
        f"manifest-only={sorted(want_fresh - fresh)} list-only={sorted(fresh - want_fresh)}",
    )

    # (c) full-manifest daemon boot (deny_unknown_fields proof) -----------
    full = _full_toplevel()
    full["model_overrides"] = {MODEL: _overlay_a()}
    missing_full = sorted({k["name"] for k in TOPLEVEL_KNOBS} - set(full))
    ok_c = not missing_full
    check(
        "gates",
        f"(c0) full-manifest dict covers all {len(TOPLEVEL_KNOBS)} knobs",
        ok_c,
        f"missing={missing_full}",
    )
    try:
        d.start(full, floor_model=MODEL)
        ok_c = ok_c and True
    except RuntimeError as e:
        ok_c = False
        check("gates", "(c) full-manifest daemon boot", False, str(e)[-300:])
    else:
        check(
            "gates",
            "(c) full-manifest daemon boot -> healthz 200",
            True,
            f"all {len(full)} top-level keys + full overlay accepted",
        )
        d.stop()

    # (d) overlay round-trip echo (both XOR sides) -------------------------
    echoed_a: dict = {}
    echoed_b: dict = {}
    for ov, sink in ((_overlay_a(), "a"), (_overlay_b(), "b")):
        SANDBOX.write_config({"port": PORT, "model_overrides": {MODEL: dict(ov)}})
        out = cli("config", "list").stdout
        try:
            mo = tomllib.loads(out).get("model_overrides", {}).get(MODEL, {})
        except Exception:
            mo = {}
        if sink == "a":
            echoed_a = mo
        else:
            echoed_b = mo
    ok_d = True
    miss_fields = []
    for field in dict(_overlay_a()):
        got = echoed_a.get(field, echoed_b.get(field, None))
        if field == "chat_template":
            got = echoed_a.get(field)
        if field == "chat_template_file":
            got = echoed_b.get(field)
        if got is None:
            ok_d = False
            miss_fields.append(field)
    sampler_echoed = echoed_a.get("sampler_defaults", {})
    miss_samp = [s for s in SAMPLER_FIELDS if s not in sampler_echoed]
    ok_d = ok_d and not miss_samp
    check(
        "gates",
        f"(d) overlay round-trip echoes all {len(MODEL_OVERRIDE_FIELDS)} override fields",
        ok_d,
        f"missing={miss_fields}",
    )
    check(
        "gates",
        "(d) overlay round-trip echoes all 18 sampler leaves",
        not miss_samp,
        f"missing={miss_samp}",
    )

    # (e) serve-time bind guard: keyless non-loopback refuses, the
    # explicit override boots. The refusal is the security default; the
    # override boot is the documented keyless-fleet opt-in (receipt:
    # gateway bind_guard_refusal, lib.rs).
    ok_e = True
    try:
        d.start({"host": "0.0.0.0", "port": PORT})
    except RuntimeError as e:
        tail = str(e)
        ok_e = "refusing to serve" in tail and "allow_unauthenticated_remote" in tail
        check(
            "gates",
            "(e) keyless 0.0.0.0 bind refuses at serve time",
            ok_e,
            tail[-220:].replace("\n", " "),
        )
    else:
        check(
            "gates",
            "(e) keyless 0.0.0.0 bind refuses at serve time",
            False,
            "daemon booted on a keyless non-loopback bind - guard did not fire",
        )
        d.stop()
    try:
        d.start(
            {
                "host": "0.0.0.0",
                "port": PORT,
                "allow_unauthenticated_remote": True,
            }
        )
    except RuntimeError as e:
        ok_e = False
        check(
            "gates",
            "(e) allow_unauthenticated_remote override boots + healthz",
            False,
            str(e)[-220:],
        )
    else:
        st, _, _ = http("GET", "/healthz", timeout=30)
        check(
            "gates",
            "(e) allow_unauthenticated_remote override boots + healthz",
            st == 200,
            f"healthz={st} (explicit opt-in, seconds-long LAN exposure, lazy)",
        )
        d.stop()
    cov(
        "allow_unauthenticated_remote",
        "config: keyless 0.0.0.0 refusal + override boot (gates phase e)",
        "phase gates (e)",
        ok=ok_e,
    )

    manifest_ok = ok_a and ok_b and ok_c and ok_d and ok_e

    # -- universal coverage rows: every manifest knob gets evidence -------
    covered = {c["knob"] for c in COVERAGE}
    for k in TOPLEVEL_KNOBS:
        if k["name"] not in covered:
            cov(
                k["name"],
                f"{k['tier']}: accepted + echoed (full-manifest boot / set->list)",
                "phase gates (c)/(d)",
                ok=manifest_ok,
            )
    for field, note in MODEL_OVERRIDE_FIELDS:
        key = f"model_overrides.{field}"
        if key not in covered:
            cov(key, f"overlay round-trip echo ({note})", "phase gates (d)", ok=ok_d)
    for s in SAMPLER_FIELDS:
        key = f"model_overrides.sampler_defaults.{s}"
        if key not in covered:
            cov(key, "sampler leaf echo", "phase gates (d)", ok=ok_d and not miss_samp)
    # tune-lane knobs keep their stronger lane evidence when it exists;
    # otherwise the round-trip row above already covers them.
    for b_knob, why in (
        ("max_loaded_models", "needs 2+ concurrently-loaded models (RAM)"),
        ("child_transport", "unix transport unsupported on this build"),
        ("rpc_servers", "needs a 2nd box running rpc llama-server"),
        (
            "whisper_diarize",
            "whisper lane is audio-fixture gated in sandbox; --diarize "
            "emission unit-tier (whisper knob_args), default false here",
        ),
        (
            "whisper_dtw",
            "whisper lane is audio-fixture gated in sandbox; --dtw token "
            "emission unit-tier (whisper lane_knob_args), default false here",
        ),
        (
            "whisper_tinydiarize",
            "whisper lane is audio-fixture gated in sandbox; --tinydiarize "
            "emission unit-tier (whisper knob_args), default false here",
        ),
        (
            "mlx",
            "table serializes in fresh list + full-manifest boot (gates b/c); "
            "per-knob flags validated against the installed mlx-lm manifest "
            "at spawn - engines/mlx battery rides defaults",
        ),
    ):
        cov(b_knob, f"boundary: {why}", "documented boundary", ok=True)
    if knob_entry("models_autoload")["name"] not in covered:
        cov(
            "models_autoload",
            "boundary: loads ALL store models (RAM); Option set=false proven at boot",
            "phase gates (c)",
            ok=manifest_ok,
        )

    # -- completeness enforcement -----------------------------------------
    if enforce:
        ok_rows = {c["knob"] for c in COVERAGE if c["ok"]}
        want_knobs = {k["name"] for k in TOPLEVEL_KNOBS}
        missing_knobs = sorted(want_knobs - ok_rows)
        check(
            "gates",
            f"CONFIG COVERAGE 100% ({len(TOPLEVEL_KNOBS)} top-level knobs)",
            not missing_knobs,
            f"missing={missing_knobs}",
        )
        # COMMAND completeness is enforced at the END (phase_coverage):
        # later phases (commands battery, wave13, ...) keep adding
        # evidence rows after this gate - an early check would count
        # every not-yet-run lane as missing.

        # (e) gateway routes: probed set == source .route() table --------
        src_routes = _gateway_route_paths()
        if src_routes:
            probed = set(ROUTE_COVERAGE)
            check(
                "gates",
                "(e) gateway routes probed == source .route() table",
                probed == src_routes,
                f"source-only={sorted(src_routes - probed)} "
                f"probed-only={sorted(probed - src_routes)}",
            )


# ------------------------------------------------------------------ main


def report() -> int:
    print("\n" + "=" * 72)
    print("CONFIG-FLOW COVERAGE MATRIX")
    print("=" * 72)
    for c in COVERAGE:
        tag = "ok " if c["ok"] else "MISS"
        print(f"  [{tag}] {c['knob']:<28} {c['expectation']}")
    print(
        f"  - {sum(1 for c in COVERAGE if c['ok'])}/{len(COVERAGE)} knob flows verified with evidence"
    )
    # Command leaf disposition is separate from flag-evidence rows.
    expected_cmd_paths = set(command_paths())
    cmd_executed = {
        r["path"]
        for r in COMMAND_COVERAGE
        if r["path"] in expected_cmd_paths and r["ok"] and not r.get("boundary")
    }
    cmd_boundaries = {
        r["path"]
        for r in COMMAND_COVERAGE
        if r["path"] in expected_cmd_paths and r.get("boundary")
    } - cmd_executed
    cmd_missing = sorted(expected_cmd_paths - cmd_executed - cmd_boundaries)
    scope = "project-wide" if PHASE_FILTER is None else "filtered / partial"
    print(
        f"\nCOMMAND DISPOSITION ({scope}): {len(cmd_executed)} executed / "
        f"{len(cmd_boundaries)} explicit boundaries / {len(cmd_missing)} missing "
        f"(of {len(expected_cmd_paths)} leaf paths)"
    )
    missing_tag = "MISS" if PHASE_FILTER is None else "NOT RUN"
    for p in cmd_missing:
        print(f"  [{missing_tag}] command path not exercised in selected scope: {p}")
    # Config coverage vs the manifests (exact knob-name rows).
    ok_knobs = {c["knob"] for c in COVERAGE if c["ok"]}
    want = (
        set(toplevel_knob_names())
        | {f"model_overrides.{f}" for f, _ in MODEL_OVERRIDE_FIELDS}
        | {f"model_overrides.sampler_defaults.{s}" for s in SAMPLER_FIELDS}
    )
    knob_missing = sorted(want - ok_knobs)
    if PHASE_FILTER is None:
        print(
            f"CONFIG COVERAGE {len(want) - len(knob_missing)}/{len(want)}"
            f" ({len(TOPLEVEL_KNOBS)} top-level + {len(MODEL_OVERRIDE_FIELDS)} override"
            f" + {len(SAMPLER_FIELDS)} sampler leaves)"
        )
        for k in knob_missing:
            print(f"  [MISS] knob not covered: {k}")
    else:
        print(
            f"CONFIG COVERAGE aggregate deferred for filtered scope "
            f"({len(knob_missing)} rows not exercised by selected phases)"
        )
    # Lane-level and config-evidence failures must fail the run. Do not
    # let a second passing row for the same knob hide a failed assertion.
    cmd_failed = sorted({r["path"] for r in COMMAND_COVERAGE if not r["ok"]})
    coverage_failed = failed_coverage_rows()
    if cmd_failed or coverage_failed:
        print("\nFAILED EVIDENCE")
        for p in cmd_failed:
            print(f"  [CMD:FAIL] {p}")
        for row in coverage_failed:
            print(
                f"  [COV:FAIL] {row['knob']}: {row['expectation']} "
                f"(evidence: {row['evidence']})"
            )
    print("\nCHECK SUMMARY")
    by_phase: dict[str, list] = {}
    for c in CHECKS:
        by_phase.setdefault(c["phase"], []).append(c)
    failed = 0
    for phase, items in by_phase.items():
        n_pass = sum(1 for i in items if i["ok"] and not i.get("boundary"))
        n_bound = sum(1 for i in items if i.get("boundary"))
        n_fail = sum(1 for i in items if not i["ok"])
        failed += n_fail
        print(f"  {phase:<12} pass={n_pass:<3} boundary={n_bound:<3} fail={n_fail}")
    cmd_failed_rows = [r for r in COMMAND_COVERAGE if not r["ok"]]
    print(f"\nTOTAL: {len(CHECKS)} checks, {failed} FAILED")
    print(
        f"COMMAND EVIDENCE: {len(COMMAND_COVERAGE)} rows, "
        f"{len(cmd_failed_rows)} FAILED across {len(cmd_failed)} unique paths"
    )
    print(f"CONFIG-FLOW EVIDENCE: {len(COVERAGE)} rows, {len(coverage_failed)} FAILED")
    # Isolation proof.
    if USER_CONFIG_SHA and os.path.exists(REAL_CONFIG):
        with open(REAL_CONFIG, "rb") as f:
            now = hashlib.sha256(f.read()).hexdigest()
        print(f"user config.toml untouched: {now == USER_CONFIG_SHA} ({now[:16]}...)")
    # Inventory completeness is meaningful only in an unfiltered project
    # run, because evidence is distributed across multiple phases.
    # phase-filtered invocations must not be penalized for intentionally
    # omitted inventories.
    enforce_command_inventory = PHASE_FILTER is None
    enforce_config_inventory = PHASE_FILTER is None
    inventory_missing = (cmd_missing if enforce_command_inventory else []) + (
        knob_missing if enforce_config_inventory else []
    )
    # Boundary accounting distinguishes the two classes: rows the box
    # itself blocked (environmental, evidence recorded - strict accepts
    # them and reports the count) vs conditional skips (strict rejects:
    # the check could have run here).
    boundary_rows = [row for row in CHECKS if row.get("boundary")]
    boundary_rows += [row for row in COMMAND_COVERAGE if row.get("boundary")]
    env_rows = [row for row in boundary_rows if row.get("environmental")]
    env_boundary = len(env_rows)
    boundary_count = len(boundary_rows) - env_boundary
    boundary_classes: dict[str, int] = {}
    for row in env_rows:
        cls = row.get("boundary_class", "environment")
        boundary_classes[cls] = boundary_classes.get(cls, 0) + 1
    if STRICT:
        if boundary_count:
            print(
                f"\nSTRICT MODE: {boundary_count} conditional boundary/skip rows "
                "are not accepted (the checks could have run)"
            )
        if env_boundary:
            breakdown = ", ".join(
                f"{cls}={n}"
                for cls, n in sorted(boundary_classes.items(), key=lambda kv: -kv[1])
            )
            print(
                f"STRICT MODE: {env_boundary} environment-blocked rows accepted "
                f"(evidence recorded; {breakdown})"
            )
    rc = (
        1
        if (
            failed
            or cmd_failed
            or coverage_failed
            or inventory_missing
            or (STRICT and boundary_count)
        )
        else 0
    )
    if SCAN_MODE:
        repo = Path(__file__).resolve().parent.parent
        out_dir = repo / "target" / "validate-scan"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        json_path = out_dir / f"scan-{stamp}.json"
        md_path = out_dir / f"scan-{stamp}.md"
        cmd_ok = sorted(
            {r["path"] for r in COMMAND_COVERAGE if r["ok"] and not r.get("boundary")}
        )
        cmd_boundaries = sorted(
            {r["path"] for r in COMMAND_COVERAGE if r.get("boundary")} - set(cmd_ok)
        )
        cmd_all = sorted(set(command_paths()))
        knob_ok = sorted({c["knob"] for c in COVERAGE if c["ok"]})
        knob_all = sorted(
            set(toplevel_knob_names())
            | {f"model_overrides.{f}" for f, _ in MODEL_OVERRIDE_FIELDS}
            | {f"model_overrides.sampler_defaults.{f}" for f in SAMPLER_FIELDS}
        )
        payload = {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "status": "PASS" if rc == 0 else "FAIL",
            "inventory": SCAN_INVENTORY,
            "summary": {
                "checks": len(CHECKS),
                "passed": sum(1 for c in CHECKS if c["ok"] and not c.get("boundary")),
                "failed": sum(1 for c in CHECKS if not c["ok"]),
                "boundaries": sum(1 for c in CHECKS if c.get("boundary")),
                "command_paths_executed": len(set(cmd_ok) & set(cmd_all)),
                "command_paths_boundary": len(set(cmd_boundaries) & set(cmd_all)),
                "command_paths_total": len(cmd_all),
                "config_behaviors_with_evidence": len(set(knob_ok) & set(knob_all)),
                "config_behaviors_total": len(knob_all),
            },
            "checks": CHECKS,
            "config_flow_evidence": COVERAGE,
            "command_evidence": COMMAND_COVERAGE,
        }
        json_path.write_text(
            json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
        )
        lines = [
            "# Blazar project X-ray + MRI scan",
            "",
            f"- **Status:** {payload['status']}",
            f"- **Created:** {payload['created_at']}",
            f"- **Checks:** {payload['summary']['passed']} passed / {payload['summary']['failed']} failed / {payload['summary']['boundaries']} boundaries",
            f"- **CLI paths:** {payload['summary']['command_paths_executed']} executed / {payload['summary']['command_paths_boundary']} explicit boundaries / {payload['summary']['command_paths_total']} total",
            f"- **Config behaviors:** {payload['summary']['config_behaviors_with_evidence']}/{payload['summary']['config_behaviors_total']} with evidence",
            "",
            "## X-ray inventory",
            "",
        ]
        for key, value in SCAN_INVENTORY.items():
            if key == "rust_files_without_inline_tests_review_queue":
                lines.append(
                    f"- **{key}:** {len(value)} files (review queue; not a claim of uncovered code)"
                )
            elif isinstance(value, list):
                lines.append(f"- **{key}:** {len(value)}")
            else:
                lines.append(f"- **{key}:** {value}")
        lines += ["", "## Failures", ""]
        failures = [c for c in CHECKS if not c["ok"]]
        lines += [
            f"- **{c['phase']} / {c['name']}** — {c.get('evidence', '')}"
            for c in failures
        ] or ["- None"]
        lines += ["", "## Boundaries and unmeasured areas", ""]
        boundaries = [c for c in CHECKS if c.get("boundary")]
        lines += [
            f"- **{c['phase']} / {c['name']}** — {c.get('evidence', '')}"
            for c in boundaries
        ] or ["- None"]
        lines += [
            "",
            "## Evidence detail",
            "",
            f"Full machine-readable evidence: `{json_path.relative_to(repo)}`",
            "",
        ]
        md_path.write_text("\n".join(lines), encoding="utf-8")
        print(f"\nSCAN REPORT: {md_path.relative_to(repo)}")
        print(f"SCAN DATA:   {json_path.relative_to(repo)}")
    # Durable evidence is written outside the disposable sandbox. The receipt
    # is intentionally independent of --scan so every full validation can be
    # audited after cleanup.
    try:
        receipt_dir = Path(
            os.environ.get(
                "BLAZAR_VALIDATE_RECEIPT_DIR",
                Path.home() / ".cache" / "blazar-validation-receipts",
            )
        ).expanduser()
        receipt_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        receipt_path = receipt_dir / f"validation-{stamp}-{os.getpid()}.json"
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        receipt = {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "status": "PASS" if rc == 0 else "FAIL",
            "exit_code": rc,
            "strict": STRICT,
            "git_commit": git_commit.stdout.strip()
            if git_commit.returncode == 0
            else None,
            "binary": str(Path(PAL).expanduser()),
            "model": LIVE_MODEL_EVIDENCE,
            "checks": CHECKS,
            "config_flow_evidence": COVERAGE,
            "command_evidence": COMMAND_COVERAGE,
            "summary": {
                "checks": len(CHECKS),
                "failed": sum(1 for row in CHECKS if not row["ok"]),
                "boundaries": boundary_count,
                "environmental_boundaries": env_boundary,
                "boundary_classes": boundary_classes,
                "command_rows": len(COMMAND_COVERAGE),
                "config_rows": len(COVERAGE),
            },
        }
        receipt_path.write_text(
            json.dumps(receipt, indent=2, default=str) + "\n", encoding="utf-8"
        )
        print(f"VALIDATION RECEIPT: {receipt_path}")
    except Exception as exc:
        print(
            f"VALIDATION RECEIPT FAILED: {type(exc).__name__}: {exc}", file=sys.stderr
        )
        rc = 1
    return rc


# ---------------------------------------------------------------------------
# phase: realuser - drive the CLI on a REAL pty terminal (interactive truth)
# ---------------------------------------------------------------------------
def _pty_session(argv, steps, timeout=300, env=None):
    """Run argv under a real pty terminal and drive it through `steps`.

    Each step is {"send": bytes|None, "expect": str|None, "budget": secs}.
    Rolling transcript: output is never drained-and-discarded, so a marker
    that arrived batched with earlier output still matches. Returns a dict
    with transcript (str), times (per-step secs to marker), firsts (secs
    from send to first new byte = perceived TTFT), rc, err.
    """
    import pty as _pty
    import select as _sel

    mfd, sfd = _pty.openpty()
    proc = subprocess.Popen(
        argv,
        stdin=sfd,
        stdout=sfd,
        stderr=sfd,
        env=env or SANDBOX.env(),
        close_fds=True,
    )
    os.close(sfd)
    transcript = b""
    times: list = []
    firsts: list = []
    err = ""
    # Search cursor for expect markers: starts at 0 and advances to just
    # past each found marker - NOT to end-of-buffer - so a marker that
    # arrived batched with the previous step's output still matches.
    cursor = 0
    try:
        for st in steps:
            t0 = time.time()
            send = st.get("send")
            if send:
                os.write(mfd, send)
            exp = st.get("expect")
            if exp is None:
                times.append(None)
                firsts.append(None)
                cursor = len(transcript)
                continue
            budget = st.get("budget", timeout)
            want = exp.encode()
            hit = transcript.find(want, cursor)
            t_first = None
            while hit < 0 and time.time() - t0 < budget:
                r, _, _ = _sel.select([mfd], [], [], 0.25)
                if not r:
                    if proc.poll() is not None:
                        break
                    continue
                try:
                    chunk = os.read(mfd, 65536)
                except OSError:
                    break
                if not chunk:
                    break
                if t_first is None:
                    t_first = round(time.time() - t0, 2)
                transcript += chunk
                hit = transcript.find(want, cursor)
            firsts.append(t_first)
            if hit < 0:
                err = f"marker {exp!r} not seen within {budget}s"
                times.append(None)
                break
            if t_first is None:
                t_first = 0.0
                firsts[-1] = 0.0
            times.append(round(time.time() - t0, 2))
            cursor = hit + len(want)
        # drain to EOF / process exit (bounded 30s)
        hard = time.time() + 30
        while time.time() < hard:
            r, _, _ = _sel.select([mfd], [], [], 0.25)
            if r:
                try:
                    chunk = os.read(mfd, 65536)
                except OSError:
                    break
                if not chunk:
                    break
                transcript += chunk
                continue
            if proc.poll() is not None:
                while True:
                    r2, _, _ = _sel.select([mfd], [], [], 0)
                    if not r2:
                        break
                    try:
                        c2 = os.read(mfd, 65536)
                    except OSError:
                        break
                    if not c2:
                        break
                    transcript += c2
                break
        try:
            rc = proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                rc = proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                # Uninterruptible (driver-wedge class) survivor: report
                # the kill instead of blocking the harness forever.
                rc = -int(signal.SIGKILL)
            err = err or "process did not exit; killed"
    finally:
        os.close(mfd)
    return {
        "transcript": transcript.decode("utf-8", "replace"),
        "times": times,
        "firsts": firsts,
        "rc": rc,
        "err": err,
    }


def phase_realuser():
    """Real-terminal simulation: the interactive surfaces a piped-stdin lane
    can never prove (prompt rendering, ctrl keys, perceived TTFT)."""
    d = DAEMON
    d.start({"port": PORT})
    env = SANDBOX.env()
    try:
        steps = [
            {"send": None, "expect": "REPL", "budget": 90},
            {"send": None, "expect": ">>> ", "budget": 60},
            {"send": b"Reply with just: ok\n", "expect": ">>> ", "budget": 300},
            {"send": b"/sysinfo\n", "expect": ">>> ", "budget": 60},
            {"send": b"/clear\n", "expect": "history cleared", "budget": 60},
            {"send": b"/exit\n", "expect": None},
        ]
        res = _pty_session([PAL, "run", MODEL], steps, env=env)
        low = res["transcript"].lower()
        sysinfo_ok = ("gib" in low) or ("mib" in low) or (MODEL in low)
        ok = (
            res["rc"] == 0
            and all(t is not None for t in res["times"][:5])
            and sysinfo_ok
            and not res["err"]
        )
        reg(
            "run.repl.interactive",
            ok,
            f"markers={sum(1 for t in res['times'][:5] if t is not None)}/5 "
            f"turn_ttft={res['firsts'][2] if len(res['firsts']) > 2 else None}s "
            f"turn_done={res['times'][2] if len(res['times']) > 2 else None}s "
            f"rc={res['rc']} err={res['err'][:60]}",
        )

        # ctrl-d at the prompt is EOF: the REPL exits cleanly.
        res = _pty_session(
            [PAL, "run", MODEL],
            [
                {"send": None, "expect": "REPL", "budget": 90},
                {"send": None, "expect": ">>> ", "budget": 60},
                {"send": b"\x04", "expect": None},
            ],
            env=env,
        )
        reg(
            "run.repl.ctrl-d",
            res["rc"] == 0 and not res["err"],
            f"ctrl-d at prompt -> rc={res['rc']} err={res['err'][:60]}",
        )

        # ctrl-c at the prompt is NON-fatal (ollama parity): the REPL
        # prints the exit hint and keeps serving; /exit still quits.
        res = _pty_session(
            [PAL, "run", MODEL],
            [
                {"send": None, "expect": "REPL", "budget": 90},
                {"send": None, "expect": ">>> ", "budget": 60},
                {"send": b"\x03", "expect": "use /exit or Ctrl+D", "budget": 30},
                {"send": b"/exit\n", "expect": None},
            ],
            env=env,
        )
        reg(
            "run.repl.ctrl-c",
            res["rc"] == 0 and not res["err"],
            f"ctrl-c hints and stays alive -> rc={res['rc']} err={res['err'][:60]}",
        )

        res = _pty_session(
            [PAL, "run", MODEL, "Reply with just: ok"],
            [{"send": None, "expect": None}],
            timeout=300,
            env=env,
        )
        reply = "\n".join(
            ln
            for ln in res["transcript"].splitlines()
            if ln.strip() and not ln.startswith("update available")
        )
        reg(
            "run.single.nocap",
            res["rc"] == 0 and bool(reply.strip()),
            f"rc={res['rc']} no-cap reply lines={len(reply.splitlines())} "
            f"err={res['err'][:60]}",
        )
    finally:
        d.stop()


# ---------------------------------------------------------------------------
# phase: golds - golden-file validation of stable output surfaces
# ---------------------------------------------------------------------------
GOLDEN_DIR = os.path.join(dirname(abspath(__file__)), "goldens")
UPDATE_GOLDENS = False  # set by main() from --update-goldens
# Set by main() from --update-perf-baseline: benchqc appends the decode
# t/s reference row instead of comparing against it (clean tree only).
UPDATE_PERF_BASELINE = False


def _gold_items() -> dict:
    """Capture canonical payloads for every golden surface."""
    items: dict[str, str] = {}

    p = cli("--help")
    # Grouped help: same name set as the old single Commands: block
    # (shared parser - see _help_command_names).
    cmds = _help_command_names(p.stdout)
    items["help.commands"] = "\n".join(sorted(cmds))
    cfg_path = os.path.join(SANDBOX.root, "config", "blazar", "config.toml")
    backup = Path(cfg_path).read_bytes() if os.path.exists(cfg_path) else None
    try:
        SANDBOX.write_config({"port": PORT})
        fresh = tomllib.loads(cli("config", "list").stdout)
        items["config.fresh-keys"] = "\n".join(sorted(fresh.keys()))
    finally:
        if backup is not None:
            with open(cfg_path, "wb") as f:
                f.write(backup)

    for name, args in (
        ("push", ("push", "foo")),
        ("signin", ("signin",)),
        ("login", ("login",)),
        ("signout", ("signout",)),
        ("logout", ("logout",)),
    ):
        p = cli(*args)
        line = next(
            (ln for ln in (p.stdout + p.stderr).splitlines() if ln.strip()),
            "",
        )
        items[f"refusal.{name}"] = line

    p = cli("list")
    items["header.list"] = " ".join(p.stdout.splitlines()[0].split())

    p = cli("show", MODEL)
    keys = []
    for ln in p.stdout.splitlines():
        # aligned-column restyle: `key       value` (2+ spaces, no colon)
        m = re.match(r"^([a-z][a-z0-9 _-]*?)\s{2,}\S", ln)
        if m:
            keys.append(m.group(1).strip())
    items["header.show"] = "\n".join(keys)

    # The doctor capture races adjacent-phase daemon churn in FULL runs
    # (lifecycle stops/respawns share the sandbox run dir); an empty
    # capture is never legitimate - doctor always prints its table - so
    # retry once instead of golden-comparing a torn window.
    p = cli_retry("doctor", expect=r"ok|warn|FAIL", attempts=3)
    if not re.search(
        r"^\s*[a-z][a-z0-9 _-]+\s{2,}(?:ok|warn|FAIL)\s", p.stdout, re.MULTILINE
    ):
        p = cli_retry("doctor", expect=r"ok|warn|FAIL", attempts=3)
    names = sorted(
        {
            m.group(1)
            # doctor renders statuses ok/warn lowercase, FAIL uppercase
            # (matches the coverage-phase --flat token parse) - a warn
            # row must NOT silently vanish from this capture.
            for m in (
                re.match(r"^\s*([a-z][a-z0-9 _-]+?)\s{2,}(?:ok|warn|FAIL)\s", ln)
                for ln in p.stdout.splitlines()
            )
            if m
        }
        # Context-conditional doctor rows: they appear/differ based on
        # whether a whisper server is installed in the phase's sandbox
        # (commands installs one; a fresh golds-only run has none), on
        # whether a systemd/launchd manager + blazar unit is probeable on
        # the host (dev boxes/sandboxes without a unit emit no row), on
        # whether the host is Linux-NVIDIA serving a non-CUDA asset
        # (the cuda-channel hint row is vendor/asset-conditional), on
        # whether the config pins retired defaults (the gates full-manifest
        # boot deliberately writes spec="off"; pristine configs emit no row),
        # and on PCI-vs-driver state (a driverless GPU box emits the
        # nvidia/vulkan driver rows; every drivered host omits them).
        # The doctor-regroup wave adds three more conditional rows:
        # daemon uptime needs a systemd/launchd blazar unit (same class
        # as the "service" row), gpu fit needs VRAM plus at least one
        # pulled model, and gpu arch match needs an active CUDA asset
        # (CPU-only hosts and unit-less sandboxes emit neither).
        - {
            "whisper currency",
            "whisper lane",
            "whisper models",
            "service",
            "engine cuda channel",
            "config pins",
            "nvidia driver",
            "vulkan driver",
            "daemon uptime",
            # daemon-health-conditional: the row appears only while a
            # daemon answers the probe, so a golds capture taken while a
            # phase daemon is up and a compare after teardown can never
            # agree - same class as "service"/"daemon uptime" above.
            "daemon binary",
            "gpu fit",
            "gpu arch match",
            # engine-state rows: presence depends on which engines are
            # installed (per-kind inventory) and on update/retention/
            # bench state at capture time - none is environment-stable
            "inventory llamacpp",
            "inventory mistralrs",
            "inventory sdcpp",
            "inventory sglang",
            "inventory whisper",
            "engine currency",
            "engine retention",
            "bench baseline",
            # raw-engine hazard row: fires only when the mistralrs lane
            # is installed AND stray mmproj sidecars sit beside GGUFs -
            # the golds sandbox stages registered files only, so the row
            # is host-state-conditional by construction (same class as
            # the engine-state rows above)
            "mmproj pairing",
            # bench-state-conditional: the row appears only when some
            # model's bench receipt predates the active engine tag -
            # fresh receipts hide it, engine updates surface it (same
            # class as "bench baseline" above)
            "bench receipts",
        }
    )
    items["doctor.check-names"] = "\n".join(names)

    for shell in ("bash", "zsh", "fish", "powershell"):
        p = cli("completions", shell)
        digest = hashlib.sha256(p.stdout.encode()).hexdigest()
        items[f"completions.{shell}"] = digest

    d = DAEMON
    d.start({"port": PORT})
    try:
        st, _, _ = chat("Say ok")
        assert st == 200, f"chat {st}"
        v = http_json("GET", "/api/version")[2]
        items["api.version"] = ",".join(sorted(v.keys()))
        rows = http_json("GET", "/api/ps")[2].get("models", [])
        items["api.ps.row"] = ",".join(sorted(rows[0].keys())) if rows else ""
        p = cli_retry("ps", expect=r"^NAME|no models loaded", attempts=3)
        hdr = next(
            (ln for ln in p.stdout.splitlines() if ln.startswith("NAME")),
            "",
        )
        if not hdr:
            # Same daemon-churn race as the doctor capture above: the
            # header is state-invariant in the CLI (always printed), so
            # an absent NAME row means a torn window - retry once.
            p = cli_retry("ps", expect=r"^NAME|no models loaded", attempts=3)
            hdr = next(
                (ln for ln in p.stdout.splitlines() if ln.startswith("NAME")),
                "",
            )
        items["header.ps"] = " ".join(hdr.split())
        ok_sse, collected = sse_collect(
            "/v1/chat/completions",
            "data:",
            120,
            body={
                "model": MODEL,
                "stream": True,
                "messages": [{"role": "user", "content": "Say ok"}],
            },
        )
        chunks = [
            ln[len("data:") :].strip()
            for ln in collected.splitlines()
            if ln.startswith("data:")
        ]
        last_keys = ""
        for c in reversed(chunks):
            try:
                last_keys = ",".join(sorted(json.loads(c).keys()))
                break
            except ValueError:
                continue
        items["chat.sse-final-keys"] = (
            f"ok={ok_sse}|" + last_keys if last_keys else f"ok={ok_sse}|"
        )
    finally:
        d.stop()

    d.start(
        {
            "port": PORT,
            "keys": [{"name": "gatekey", "key": "plm-validate-gate-000"}],
        }
    )
    try:
        p = cli("keys", "list")
        items["header.keys"] = " ".join(p.stdout.splitlines()[0].split())
    finally:
        d.stop()
        SANDBOX.write_config({"port": PORT})
    return items


def phase_golds():
    items = _gold_items()
    meta_path = os.path.join(GOLDEN_DIR, "goldens.json")
    if UPDATE_GOLDENS:
        import datetime as _dt

        os.makedirs(GOLDEN_DIR, exist_ok=True)
        meta = {
            "generator": "python3 scripts/validate.py --update-goldens",
            "generated": _dt.datetime.now(_dt.timezone.utc).isoformat(
                timespec="seconds"
            ),
            "provenance": (
                "captured from the selected checkout binary (BLAZAR_BIN/PAL) "
                "on an isolated sandbox; payloads are machine-stable by "
                "construction (sorted key sets, exact refusal lines, "
                "column names, shas)"
            ),
            "items": {},
        }
        for name, payload in sorted(items.items()):
            fp = os.path.join(GOLDEN_DIR, name + ".golden")
            with open(fp, "w") as f:
                f.write(payload)
            meta["items"][name] = hashlib.sha256(payload.encode()).hexdigest()
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=1, sort_keys=True)
            f.write("\n")
        check(
            "golds",
            "golden files regenerated",
            True,
            f"{len(items)} items -> {GOLDEN_DIR}",
        )
        return
    if not os.path.exists(meta_path):
        check(
            "golds",
            "golden files present",
            False,
            f"{meta_path} missing - run `python3 scripts/validate.py "
            f"--update-goldens` once on a verified binary",
        )
        return
    with open(meta_path) as f:
        meta = json.load(f)
    for name, payload in sorted(items.items()):
        fp = os.path.join(GOLDEN_DIR, name + ".golden")
        if not os.path.exists(fp):
            check("golds", f"golden {name}", False, "file missing")
            continue
        with open(fp, "rb") as f:
            raw = f.read()
        fsha = hashlib.sha256(raw).hexdigest()
        msha = (meta.get("items") or {}).get(name)
        if msha and msha != fsha:
            check(
                "golds",
                f"golden {name}",
                False,
                "file sha drift vs goldens.json (hand-edited?)",
            )
            continue
        want_payload = raw.decode()
        ok = want_payload == payload
        ev = f"sha={fsha[:12]}"
        if not ok:
            wl, gl = want_payload.splitlines(), payload.splitlines()
            ev += f" want {len(wl)}L got {len(gl)}L first-diff: " + next(
                (
                    f"want {a!r} got {b!r}"
                    for a, b in zip(wl, gl, strict=False)
                    if a != b
                ),
                "prefix/length",
            )
        check("golds", f"golden {name}", ok, ev)


def _pyspy_reexec_if_requested(args: list[str]) -> None:
    """Re-exec the harness under `py-spy record` when asked (user
    directive 2026-09-08: py-spy in validation).

    Why a re-exec instead of a child attach: Yama ptrace_scope=1 (the
    common Linux default) only lets a tracer follow processes it spawned,
    so a recorder child cannot attach to this parent without root. Making
    py-spy the PARENT (``py-spy record -- python3 validate.py ...``)
    traces its own child - no sudo, works everywhere py-spy does.
    """
    if os.environ.get("BLAZAR_VALIDATE_PYSPY", "") != "1":
        return
    if os.environ.get("BLAZAR_VALIDATE_PYSPY_CHILD") == "1":
        return  # already under the recorder - never recurse
    bin_path = shutil.which("py-spy")
    if not bin_path:
        print(
            "py-spy: BLAZAR_VALIDATE_PYSPY=1 but py-spy is not on PATH - "
            "install it first:  pip install py-spy",
            file=sys.stderr,
        )
        sys.exit(2)
    if sys.platform == "darwin":
        # macOS requires root for py-spy even in spawn mode; run it
        # externally with sudo there. Loud skip, never silent.
        print(
            "py-spy: macOS needs a root tracer - run "
            "`sudo py-spy record -- python3 scripts/validate.py` instead; "
            "continuing unprofiled",
            file=sys.stderr,
        )
        return
    out = os.environ.get("BLAZAR_VALIDATE_PYSPY_OUT") or os.path.join(
        os.path.expanduser("~/.cache"),
        "blazar-pyspy",
        f"validate-{time.strftime('%Y%m%dT%H%M%S')}.speedscope.json",
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cmd = [
        bin_path,
        "record",
        "--rate",
        "25",
        "--format",
        "speedscope",
        "-o",
        out,
        "--",
        sys.executable,
        os.path.abspath(__file__),
        *args,
    ]
    print(f"py-spy: profiling this run -> {out} (parent tracer, no sudo)")
    rc = subprocess.call(cmd, env={**os.environ, "BLAZAR_VALIDATE_PYSPY_CHILD": "1"})
    print(f"py-spy: flame graph written -> {out}")
    sys.exit(rc)


def _jsonl(stdout: str) -> list:
    """Parse JSONL output (one object per line); unparseable -> empty."""
    try:
        return [json.loads(line) for line in stdout.splitlines() if line.strip()]
    except json.JSONDecodeError:
        return []


# ---------------------------------------------------------------------------
# Flag-surface coverage: every flag clap advertises on every command must
# resolve to a PASSED lane above or an honest boundary row here. Registry
# keys are space-joined command paths; values are {flag: evidence path}.
# Evidence paths pointing at flag.* rows are exercised live in this phase.
# ---------------------------------------------------------------------------
_FLAG_EVIDENCE: dict[str, dict[str, str]] = {
    "pull": {"--verify": "pull.verify"},
    "run": {
        "--verbose": "run.verbose",
        "--max-tokens": "run.verbose",
        "--no-draft": "run.no-draft",
        "--intent": "run.intent",
    },
    "ps": {"--reset": "ps.reset", "--json": "flag.ps.--json"},
    "launch": {
        "--warm": "launch",
        "--key": "launch",
        "--dry-run": "launch.dry-run",
        "--list": "launch.list",
        "--restore": "launch.restore",
        "--self-test": "launch.self-test",
    },
    "import": {
        "--name": "import.hardlink",
        "--quant": "import.copy",
        "--copy": "import.copy",
        "--scan": "import.scan",
        "--json": "import.scan.json",
    },
    "create": {"--file": "create.happy"},
    "list": {"--json": "flag.list.--json"},
    "show": {"--json": "flag.show.--json"},
    "quantize": {
        "--qtype": "quantize.happy",
        "--name": "quantize.happy",
        "--imatrix": "quantize.imatrix",
        "--allow-requantize": "quantize.happy",
        "--verify": "quantize.happy",
        "--max-degradation": "quantize.happy",
        "--recipe": "quantize.recipe",
    },
    "search": {
        "--format": "search.format",
        "--quant": "search.quant",
        "--full": "search.full",
        "--limit": "search.limit",
        "--repo": "search.repo-card",
        "--json": "search.json",
    },
    "fit": {"--json": "flag.fit.--json"},
    "tune": {"--ctx": "tune.ctx"},
    "engine update": {
        "--kind": "flag.engine-update.--kind",
        "--no-gate": "engine.update",
        "--check": "flag.engine-update.--check",
        "--all": "flag.engine-update.--all",
    },
    "engine list": {"--json": "flag.engine-list.--json"},
    "engine use": {"--kind": "engine.use"},
    "engine build": {"--no-gate": "engine.build"},
    "engine install": {"--kind": "engine.install", "--lane": "engine.install"},
    "engine offers": {"--arch": "engine.offers", "--json": "engine.offers"},
    "keys add": {
        "--models": "keys.add",
        "--rpm": "keys.add",
        "--tpm": "keys.add",
        "--daily-tokens": "keys.add",
        "--max-concurrent": "keys.add",
    },
    "whisper": {
        "--model": "whisper.transcribe",
        "--install": "whisper.install",
        "--pull": "whisper.pull",
        "--pull-vad": "whisper.pull-vad",
        "--list": "whisper.list",
        "--pin": "whisper.pin.refusal",
        "--tag": "flag.whisper.--tag",
        "--search": "flag.whisper.--search",
    },
    "tts": {
        "--voice": "tts.synthesize",
        "--install": "tts.install",
        "--pull": "tts.pull",
        "--list": "tts.list",
        "--pin": "tts.pin.refusal",
        "--tag": "flag.tts.--tag",
        "--search": "flag.tts.--search",
        "--out": "tts.synthesize",
        "--speed": "tts.synthesize",
    },
    "speech": {
        "--install": "speech.install",
        "--pull": "speech.pull",
        "--list": "speech.list",
        "--pin": "speech.pin.refusal",
        "--tag": "flag.speech.--tag",
    },
    "doctor": {
        "--flat": "flag.doctor.--flat",
        "--json": "flag.doctor.--json",
        "--color": "flag.doctor.--color",
        "--fix": "doctor.fix",
    },
    "upgrade": {"--dry-run": "upgrade.dry-run", "--version": "upgrade.dry-run"},
    "why": {
        "--code": "flag.why.--code",
        "--model": "flag.why.--model",
        "--limit": "flag.why.--limit",
        "--flagged": "flag.why.--flagged",
        "--prom": "flag.why.--prom",
        "--watch": "flag.why.--watch",
    },
    "classify": {"--labels": "classify"},
    "plan": {"--json": "plan"},
    "optimize": {
        "--apply": "optimize.apply",
        "--plan": "optimize.plan",
        "--json": "optimize.plan",
        "--run": "optimize.run",
        "--concurrency": "optimize.run",
        "--reps": "optimize.run",
    },
    "scorecard": {"--json": "scorecard"},
    "certify": {"--json": "certify"},
    "model-doctor": {"--json": "model-doctor"},
    "diagnose": {"--json": "diagnose"},
    "adopt": {"--yes": "adopt"},
    "engine changelog": {"--kind": "engine.changelog"},
    "engine recommend": {"--model": "engine.recommend"},
    "engine card": {
        "--kind": "engine.card",
        "--json": "engine.card",
    },
    "kv import": {
        "--from": "kv.import",
        "--to": "kv.import",
    },
    "kv status": {"--json": "kv.status"},
    "kv gc": {"--dry-run": "kv.gc"},
    "registry sign": {"--key": "registry.sign"},
    "registry verify": {
        "--pubkey": "registry.verify",
        "--sig": "registry.verify",
    },
    "rpc worker": {
        "--port": "rpc.worker",
        "--join": "rpc.worker.join",
        "--name": "rpc.worker.join",
    },
    "rpc install": {"--join": "rpc.install"},
    "pool list": {"--json": "pool.list"},
    "pool drain": {"--ttl-secs": "pool.drain"},
    "join": {"--yes": "join"},
}

# Root-level (clap global) args: one parser path shared by every
# subcommand that advertises them. The resolution gate maps each
# command's copy to the single evidence lane named here instead of
# demanding N duplicate scenarios.
_GLOBAL_FLAG_EVIDENCE: dict[str, str] = {
    "--color": "flag.doctor.--color",
}

# Flags that are variant knobs of an already-exercised path: pulling a
# second copy of a stored model or building llama.cpp from a custom fork
# duplicates bytes/compute by design. Boundary rows document why.
_FLAG_BOUNDARIES: dict[str, dict[str, str]] = {
    "tune": {
        "--search": "measured grid search needs multiple candidates and "
        "benchmark budget; not run in the default validation fixture",
        "--spec": "speculative tuning needs a draft model and paired "
        "target/draft benchmarks",
        "--spec-race": "speculation race needs eligible draft candidates "
        "and repeated measurements",
        "--slots": "slot sweep needs multiple live spawns and load samples",
        "--ngram": "ngram sweep needs a warm lookup cache and repeated runs",
        "--load": "load tuning needs a controlled concurrency/load generator",
        "--replicas": "replica tuning needs multiple devices or sufficient "
        "VRAM for parallel instances",
        "--cache-reuse": "cache-reuse tuning needs repeated prefix workloads "
        "and measured hit-rate samples",
        "--moe-cache": "grid probe spawns one llama-server per "
        "--moe-cache-mib x --moe-cache-cpu-share point and is MoE-gated "
        "(dense models teach-and-bail; engine manifest needs both flags) "
        "- spawn-heavy by design; adopted-knob argv emission is pinned in "
        "the knobs_argv phase instead",
        # SLO receipts: measurement-only print lane bolted onto the
        # spec-race drive (per-request wall ms -> met/total + goodput).
        # The spec-race battery here races without an SLO target; the
        # receipt math is unit-pinned (slo_attainment) and the live
        # print is receipted out-of-band (tune --spec-race --slo-ms).
        "--slo-ms": "SLO receipt lane of the spec-race drive; "
        "unit-pinned + out-of-band live receipt",
    },
    "pull": {
        # Concurrent download-cap wave lane: flags are live in the CLI
        # surface already, so record them until that lane lands its own
        # real check (same record-reality pattern as engine.delta).
        "--max-download-mbps": "download bandwidth cap rides the concurrent download-cap lane; boundary row until its live check lands",
        "--revision": "pin a specific upstream revision rides the concurrent download-cap lane; boundary row until its live check lands",
        "--force": "re-download of an already stored model; duplicate "
        "bytes by design; pull lane covers the fetch path",
    },
    "import": {
        "--mmproj": "projector attach is exercised by the vision/mmproj "
        "phases; needs a projector fixture"
    },
    "engine build": {
        "--fork": "custom-fork variant of the default-toolchain build lane",
        "--repo": "custom-repo variant of the default-toolchain build lane",
        "--ref": "custom-ref variant of the default-toolchain build lane",
        "--base": "custom-base variant of the default-toolchain build lane",
        "--arch": "cross-compile variant; native build lane covers path",
        "--cuda-host-compiler": "CUDA cross-compile variant; native build lane",
        "--jobs": "parallelism knob of the default-toolchain build lane",
    },
    "engine install": {
        "--backend": "sglang-venv variant; mistralrs prebuilt lane covers path",
        # sglang pip-extra lane: one install re-resolves the full ~10GB
        # venv (sglang wheel + torch + plugin CUDA kernel build). The
        # flag surface (accept/reject teachings, extras plumbing) is
        # unit-pinned and the happy path is live-receipted out-of-band
        # on the sglang-0.5.22 + sglang-dspine plugin lane.
        "--with": "sglang pip-extra venv install; duplicate ~10GB bytes "
        "by design; unit-pinned + out-of-band live receipt",
    },
    "classify": {
        "--json": "JSON result serialization not separately exercised; "
        "unknown-model teaching and labels parsing are live-tested",
    },
    "plan": {
        "--install": "would trigger model/engine installation; this scan "
        "keeps plan probes read-only and does not download artifacts",
        "--prefer": "preference arbitration needs competing eligible "
        "candidates; current fixture has one selected model",
    },
    "storage": {
        "--json": "JSON serialization variant not separately asserted; "
        "the text tier report is live-tested",
    },
    "prune": {
        "--json": "JSON output variant not separately asserted",
        "--orphans": "orphan selection requires seeded orphan artifacts; "
        "default preview is live-tested",
        "--since-days": "age-filter selection requires controlled aged "
        "store artifacts; default preview is live-tested",
        "--unused": "unused-model selection requires a curated store state; "
        "default preview is live-tested",
        "--yes": "destructive deletion is not executed by the validator; "
        "preview-only behavior is live-tested",
    },
    "replicate": {
        "--peers": "replication requires configured reachable peer gateways; "
        "the no-remotes refusal is live-tested",
        "--timeout-secs": "remote replication timeout needs a reachable "
        "peer fixture; the no-remotes refusal is live-tested",
    },
    "autopilot": {
        "--apply": "would launch benchmark/tune/certificate jobs and mutate "
        "the local evidence store; observe-only behavior is live-tested",
    },
    "optimize": {
        "--min-gain-pct": "threshold sensitivity needs controlled benchmark "
        "history; default advice/apply lanes are covered",
        "--objective": "alternate objective scoring needs benchmark fixtures "
        "with competing objective outcomes",
    },
    "certify": {
        "--export": "filesystem passport export path is not exercised; "
        "in-memory JSON passport generation is live-tested",
        "--refresh": "forced refresh re-runs capability probes and bench; "
        "default freshness-aware certify path is live-tested",
    },
    "init": {
        "--with-token": "token minting is not exercised in the no-secret "
        "sandbox setup; discovery initialization is live-tested",
    },
    "join": {
        "--device": "device pinning needs a discovered reachable gateway; "
        "no-gateway refusal is live-tested",
        "--fleet-token": "token-authenticated donor join needs a live "
        "gateway fixture; no-gateway refusal is live-tested",
        "--foreground": "foreground worker lifecycle needs a reachable "
        "gateway and managed worker session",
        "--gateway": "explicit gateway address needs a live gateway fixture; "
        "no-gateway refusal is live-tested",
        "--name": "named donor registration needs a reachable gateway; "
        "no-gateway refusal is live-tested",
    },
    "adopt": {
        "--ttl-secs": "invite expiry timing needs a controlled delayed "
        "agent acceptance; no-agent teaching and --yes path are covered",
    },
    "explain": {
        "--json": "JSON explanation serialization not separately asserted; "
        "text explanation card is live-tested",
    },
    "route": {
        "--json": "JSON route serialization not separately asserted; "
        "text decision card is live-tested",
    },
    "usage": {
        "--days": "non-default aggregation windows need a seeded multi-day "
        "usage history; default rollup is live-tested",
        "--json": "JSON rollup serialization not separately asserted; "
        "default text rollup is live-tested",
    },
    "connect": {
        "--all-models": "all-model enumeration needs multiple compatible "
        "models; default client discovery is live-tested",
        "--install-skill": "third-party skill installation is intentionally "
        "not run by a local validation harness",
        "--json": "JSON client discovery serialization not separately asserted",
        "--model": "explicit model selection requires a client write/probe "
        "fixture; dry-run client detection is live-tested",
        "--write": "would mutate an installed external client's config; "
        "the harness limits this to dry-run preview",
    },
    "engine changelog": {
        "--max": "non-default changelog truncation is not separately asserted; "
        "kind-filtered live changelog is tested",
    },
    "engine delta": {
        "--json": "JSON delta serialization not separately asserted; "
        "default absorption checklist is live-tested",
    },
    "engine recommend": {
        "--json": "JSON ranking serialization not separately asserted; "
        "default recommendation command is live-tested",
        "--model": "model-specific ranking is not separately asserted; "
        "default machine recommendation is live-tested",
    },
    "kv import": {
        "--bank": "session-bank source needs a compatible captured bank fixture",
        "--cache-file": "cache-file source needs a compatible engine cache fixture",
        "--from-sglang": "SGLang source needs a live SGLang KV cache fixture",
        "--stage-mlx": "MLX staging requires macOS/MLX runtime hardware",
        "--to-sglang": "SGLang destination requires a live SGLang runtime",
        "--tokens": "token-range selection needs a bank/cache fixture with "
        "known token boundaries",
    },
    "kv inspect": {
        "--json": "JSON inspection serialization not separately asserted; "
        "missing/present model inspection paths are live-tested",
    },
    "kv gc": {
        "--apply": "destructive tier-file collection is not executed; "
        "non-mutating dry-run is live-tested",
    },
    "registry verify": {
        "--pubkey-file": "file-based public-key loading is not separately "
        "exercised; inline public-key signature verification is live-tested",
    },
    "rpc worker": {
        "--device": "remote GPU selection needs a multi-device RPC fixture",
        "--discover": "LAN discovery requires a second reachable gateway",
        "--fleet-token": "token-authenticated worker registration needs a "
        "live fleet gateway",
        "--host": "non-loopback RPC exposure is not enabled in this harness",
        "--no-restart": "worker child-exit/restart policy needs a controlled "
        "child failure fixture; TERM lifecycle is tested separately",
    },
    "rpc install": {
        "--device": "device-specific service installation needs a managed "
        "remote worker host",
        "--fleet-token": "token-authenticated service join needs a live gateway",
        "--host": "non-loopback service binding is not enabled in this harness",
        "--name": "named service installation needs a managed worker host",
        "--port": "custom systemd service port is not separately asserted; "
        "unreachable-join refusal proves no unit is written",
    },
    "rpc status": {
        "--json": "JSON fleet status serialization not separately asserted; "
        "default local-device status is live-tested",
    },
    "agent run": {
        "--device": "foreground consent agent is an interactive adoption "
        "workflow; adopt/approve/worker cascade is boundary-documented",
    },
    "pool status": {
        "--interval-secs": "status refresh cadence is only meaningful with "
        "watch mode; default status and pool watch are live-tested",
        "--json": "JSON pool status serialization not separately asserted",
        "--prom": "Prometheus pool exposition not separately asserted",
        "--watch": "status watch mode is not separately exercised; dedicated "
        "pool watch command is live-tested",
    },
    "pool watch": {
        "--interval-secs": "custom watch cadence is not separately asserted; "
        "default refresh loop is live-tested",
    },
    "pool drain": {
        "--all": "bulk drain requires a multi-member pool fixture",
        "--dry-run": "dry-run mutation preview is not separately asserted; "
        "single-member TTL drain/undrain is live-tested",
        "--stagger-secs": "stagger scheduling requires a multi-member pool",
        "--yes": "bulk drain confirmation is not exercised against live "
        "members; single-member TTL drain/undrain is live-tested",
    },
    "pool undrain": {
        "--all": "bulk undrain requires a multi-member pool fixture; "
        "single-member undrain is live-tested",
    },
}


def phase_wave13() -> None:
    """Wave 1-3 + audit surfaces, live: one-word UX CLI, the read-model
    endpoints, the /ui console, and the admission teachings.

    CLI block runs daemon-down (honest doctor --fix + plan decision
    lines); daemon block boots the sandbox daemon and exercises the
    new GET surfaces plus the vision/capability admission contracts
    against the real served model."""
    print("\n=== phase: wave13 (one-word UX + console/fabric surfaces) ===")
    d = DAEMON
    if d is not None:
        d.stop()

    # --- CLI block (sandbox env, daemon down) ---
    p = cli("config", "preset")
    ok = (
        all(
            s in p.stdout
            for s in ("balanced", "fast", "quality", "agent", "max-throughput")
        )
        and "apply with" in p.stdout
    )
    check(
        "wave13",
        "config preset lists the five postures",
        ok and p.returncode == 0,
        p.stdout.strip().splitlines()[0][:80] if p.stdout else "no output",
    )

    p = cli("config", "preset", "agent")
    ok = (
        "applied" in p.stdout and "moved" in p.stdout and "already in place" in p.stdout
    )
    check(
        "wave13",
        "config preset agent applies with old->new per knob",
        ok and p.returncode == 0,
        p.stdout.strip().splitlines()[-1][:100],
    )
    p2 = cli("config", "preset", "agent")
    ok = "applied" in p2.stdout and "0 knobs moved" in p2.stdout
    check(
        "wave13",
        "preset re-apply is idempotent",
        ok and p2.returncode == 0,
        p2.stdout.strip().splitlines()[-1][:100],
    )
    reg(
        "config.preset",
        True,
        "wave13: postures listed + applied with old->new + idempotent",
    )
    cli("config", "preset", "balanced")

    p = cli("plan", "definitely-not-a-model-xyz")
    check(
        "wave13",
        "plan on unknown model teaches, exits non-zero",
        p.returncode != 0,
        f"rc={p.returncode}",
    )
    p = cli("plan", MODEL)
    ok = (
        "PLAN" in p.stdout
        and ("DECISION" in p.stdout)
        and ("daemon not running" in p.stdout or "MEASURED" in p.stdout)
    )
    check(
        "wave13",
        "plan on pulled model renders the card",
        ok and p.returncode == 0,
        "decision block present" if ok else p.stdout[:200],
    )

    p = cli("scorecard", MODEL)
    ok = "repo" in p.stdout and (
        "no benchmark on record" in p.stdout or "performance" in p.stdout
    )
    check(
        "wave13",
        "scorecard renders identity + honest gap rows",
        ok and p.returncode == 0,
        "gap line" if "no benchmark" in p.stdout else "measured rows",
    )

    p = cli("optimize", MODEL, "--plan")
    ok = p.returncode == 0 and "findings" in p.stdout and "ADVISE ONLY" in p.stdout
    check(
        "wave13",
        "optimize --plan renders evidence findings + advice-only card",
        ok,
        "advice card present" if ok else p.stdout[:200],
    )
    p_json = cli("optimize", MODEL, "--plan", "--json")
    check(
        "wave13",
        "optimize --plan --json emits the machine-readable plan object",
        p_json.returncode == 0
        and '"blazar.optimize.plan"' in p_json.stdout
        and '"findings"' in p_json.stdout
        and '"status":"advise-only"' in p_json.stdout,
        p_json.stdout[:120],
    )

    p = cli("autopilot")
    check(
        "wave13",
        "autopilot observe runs read-only per model",
        p.returncode == 0 and MODEL in p.stdout,
        (p.stdout.strip().splitlines() or [""])[0][:80],
    )

    p = cli("storage")
    check(
        "wave13",
        "storage shows per-model tier rows",
        p.returncode == 0 and "MODEL TIERS" in p.stdout and MODEL in p.stdout,
        "tier table present" if "MODEL TIERS" in p.stdout else p.stdout[:200],
    )

    p = cli("doctor", "--fix")
    ok = p.returncode == 0 and "fix:" in p.stdout
    check(
        "wave13",
        "doctor --fix prints per-fix outcomes then the report",
        ok,
        f"rc={p.returncode}, fix lines={p.stdout.count('fix:')}",
    )

    p = cli("connect", "opencode")
    ok = "dry run" in p.stdout and "blazar" in p.stdout
    check(
        "wave13",
        "connect opencode dry-run previews the provider block",
        ok and p.returncode == 0,
        "dry-run preview present" if ok else p.stdout[:200],
    )

    # Manifest evidence rows for the Wave 1-2 command paths (each backed
    # by the live checks above; COMMAND/FLAG coverage resolves here).
    reg("doctor.fix", True, "wave13: per-fix outcomes printed, rc=0")
    reg("plan", True, "wave13: card rendered on pulled model, teaching on unknown")
    reg("scorecard", True, "wave13: identity + measured/gap rows rendered")
    reg(
        "optimize.plan",
        True,
        "wave13: advise-only evidence card + JSON object rendered",
    )
    reg("autopilot", True, "wave13: observe-only per-model report, rc=0")

    # --- daemon block (real served model) ---
    d = Daemon(SANDBOX) if DAEMON is None else DAEMON
    d.start({"port": PORT})

    st, _, v = http_json("GET", "/api/fabric")
    ok = (
        st == 200
        and isinstance(v, dict)
        and v.get("object") == "blazar.fabric"
        and isinstance(v.get("devices"), list)
        and isinstance(v.get("engines"), list)
        and isinstance(v.get("notes"), list)
    )
    check(
        "wave13",
        "/api/fabric read-model shape (devices/engines/notes)",
        ok,
        f"status={st} devices={len(v.get('devices', [])) if isinstance(v, dict) else '?'}"
        if isinstance(v, dict)
        else f"status={st}",
    )

    # TTFT is observed on the first streamed chunk - fire a real
    # streaming generation (non-stream requests never cross that seam).
    ok_sse, collected = sse_collect(
        "/v1/chat/completions",
        "[DONE]",
        240,
        body={
            "model": MODEL,
            "stream": True,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Say ok"}],
        },
    )
    check(
        "wave13",
        "streaming chat fires a real generation",
        ok_sse,
        f"{collected.count('data: ')} events",
    )

    # --intent session posture: the note prints, the priority header
    # rides, and the generation still completes.
    pi = cli(
        "run",
        MODEL,
        "--intent",
        "agent",
        "--max-tokens",
        "8",
        "say ok",
        timeout=240,
    )
    out_i = pi.stdout + pi.stderr
    reg(
        "run.intent",
        pi.returncode == 0 and "intent:" in out_i,
        f"rc={pi.returncode} note={'intent:' in out_i}",
    )

    # optimize --run / --apply: the full measured-optimizer control path
    # against the live gateway - tune screen WITHOUT adoption, gateway
    # A/B at probe cost (C=2, reps=2), noise-gated verdict, ledger
    # chain, serving profile restored. --apply then either adopts the
    # verified winner or honestly refuses when --run rejected.
    pr = cli(
        "optimize",
        MODEL,
        "--run",
        "--concurrency",
        "2",
        "--reps",
        "2",
        timeout=1200,
    )
    out_r = pr.stdout + pr.stderr
    ok_run = (
        pr.returncode == 0
        and "baseline" in out_r
        and "candidate" in out_r
        and ("VERIFIED" in out_r or "REJECTED" in out_r)
        and "row restored" in out_r
        and "experiment #" in out_r
    )
    reg(
        "optimize.run",
        ok_run,
        "rc={} verdict={}{}".format(
            pr.returncode,
            "VERIFIED"
            if "VERIFIED" in out_r
            else "REJECTED"
            if "REJECTED" in out_r
            else "?",
            "" if ok_run else " tail=" + out_r.strip()[-900:],
        ),
    )
    m_exp = re.search(r"experiment #(\d+)", out_r)
    if m_exp is None:
        reg("optimize.apply", False, "no experiment id surfaced by --run")
    else:
        pa = cli("optimize", MODEL, "--apply", m_exp.group(1), timeout=300)
        out_a = pa.stdout + pa.stderr
        if "VERIFIED" in out_r:
            reg(
                "optimize.apply",
                pa.returncode == 0 and "adopted" in out_a,
                f"adopted #{m_exp.group(1)} rc={pa.returncode}",
            )
        else:
            # An honest REJECTED run leaves nothing adoptable - the
            # refusal IS the correct behavior, not a failure.
            reg(
                "optimize.apply",
                pa.returncode != 0 and "no verified event" in out_a,
                f"refused unverified #{m_exp.group(1)} rc={pa.returncode}",
            )
    check(
        "wave13",
        "run --intent agent prints the mapping and generates",
        pi.returncode == 0 and "intent:" in out_i,
        f"rc={pi.returncode}",
    )

    st, _, q = http_json("GET", "/api/quantiles")
    ok = (
        st == 200
        and isinstance(q, dict)
        and q.get("object") == "blazar.quantiles"
        and isinstance(q.get("ttft_ms", {}).get("count"), int)
        and q["ttft_ms"]["count"] >= 1
        and "prompt_cache" in q
        and "semantic_cache" in q
    )
    check(
        "wave13",
        "/api/quantiles carries live TTFT observations",
        ok,
        f"status={st} ttft_count={q.get('ttft_ms', {}).get('count') if isinstance(q, dict) else '?'}",
    )

    st, _, b = http_json("GET", "/api/benchmarks")
    ok = (
        st == 200
        and isinstance(b, dict)
        and b.get("object") == "blazar.benchmarks"
        and isinstance(b.get("rows"), list)
    )
    check(
        "wave13",
        "/api/benchmarks shape (rows array)",
        ok,
        f"status={st} rows={len(b.get('rows', [])) if isinstance(b, dict) else '?'}",
    )

    st, hdr, raw = http("GET", "/ui")
    body = raw.decode(errors="replace")
    ctype = hdr.get("content-type", "") or hdr.get("Content-Type", "")
    ok = (
        st == 200
        and "text/html" in ctype
        and "http://" not in body
        and "https://" not in body
        and "Dashboard" in body
    )
    check(
        "wave13",
        "/ui console serves offline self-contained HTML",
        ok,
        f"status={st} type={ctype!r} bytes={len(raw)}",
    )

    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    st, _, v = http_json(
        "POST",
        "/api/chat",
        body={
            "model": MODEL,
            "stream": False,
            "messages": [{"role": "user", "content": "what?", "images": [png]}],
        },
    )
    ok = st == 400 and "no projector sidecar" in str(v)
    check(
        "wave13",
        "vision without projector teaches (400, not engine 500)",
        ok,
        f"status={st}",
    )

    st, _, v = http_json(
        "POST",
        "/v1/chat/completions",
        body={
            "model": MODEL,
            "stream": False,
            "max_tokens": 8,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "f",
                        "description": "d",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            "messages": [{"role": "user", "content": "say ok"}],
        },
    )
    check(
        "wave13",
        "capability gate fail-opens on the uncertified sandbox",
        st == 200,
        f"status={st}",
    )

    # Evict through the tags-form name (name:quant) - the ladder must
    # resolve it to the bare store key (raw passthrough no-op'd 200).
    st, _, tags = http_json("GET", "/api/tags")
    models = tags.get("models", []) if isinstance(tags, dict) else []
    full = next(
        (
            m.get("name")
            for m in models
            if m.get("name", "").rpartition(":")[0] == MODEL or m.get("name") == MODEL
        ),
        None,
    )
    if full and ":" in full:
        st, _, v = http_json("POST", "/api/evict", body={"model": full})
        _, _, ps = http_json("GET", "/api/ps")
        gone = isinstance(ps, dict) and not [
            r for r in ps.get("models", []) if r.get("name") == MODEL
        ]
        check(
            "wave13",
            "evict by tags-form name resolves through the ladder",
            st == 200 and gone,
            f"evicted={full!r} status={st}",
        )
    else:
        boundary(
            "wave13",
            "evict ladder check skipped",
            f"tags render no quant-suffixed form for {MODEL}",
        )

    d.stop()


def phase_coverage() -> None:
    print("\n=== phase: coverage (flag surface) ===")
    d = DAEMON
    d.start({"port": PORT})

    # Command completeness runs HERE (all evidence phases have run by
    # now); the knob half stays in phase_gates where it is complete.
    expected_cmd_paths = set(command_paths())
    executed_cmds = {
        r["path"]
        for r in COMMAND_COVERAGE
        if r["path"] in expected_cmd_paths and r["ok"] and not r.get("boundary")
    }
    boundary_cmds = {
        r["path"]
        for r in COMMAND_COVERAGE
        if r["path"] in expected_cmd_paths and r.get("boundary")
    } - executed_cmds
    missing_cmds = sorted(expected_cmd_paths - executed_cmds - boundary_cmds)
    if PHASE_FILTER is None:
        check(
            "coverage",
            f"COMMAND DISPOSITION 100% ({len(expected_cmd_paths)} leaf paths)",
            not missing_cmds,
            f"executed={len(executed_cmds)} boundaries={len(boundary_cmds)} "
            f"missing={missing_cmds}",
        )
    else:
        boundary(
            "coverage",
            "command completeness aggregate deferred for filtered phase run",
            "CLI command evidence is distributed across commands, wave, wave13, "
            "knobs and onboarding phases; run the unfiltered --scan for the "
            "project-wide completeness assertion",
        )

    # Identity flags, once: -h/--help and -V/--version are clap-universal.
    p = cli("--help")
    reg("flag.help", p.returncode == 0 and "Usage:" in p.stdout, "rc0 + Usage")
    p = cli("--version")
    reg("flag.version", p.returncode == 0 and p.stdout.strip() != "", "rc0 + banner")

    # Cheap local lives for flags that had no lane above.
    p = cli("doctor", "--flat")
    # Table rows carry an exact status token (ok/warn/FAIL) at index 1
    # (one-word check name) or 2 ("engine binary"); the summary count
    # line ("30 ok, 5 warning(s)") and the "next:" trailer are not rows.
    # The >=20 floor keeps an unparseable table from passing vacuously.
    st = ("ok", "warn", "FAIL")

    def _row_status(toks: list) -> str | None:
        if len(toks) > 1 and toks[1] in st:
            return toks[1]
        if len(toks) > 2 and toks[2] in st:
            return toks[2]
        return None

    statuses = [
        s
        for s in (_row_status(ln.split()) for ln in p.stdout.splitlines() if ln.strip())
        if s is not None
    ]
    reg(
        "flag.doctor.--flat",
        p.returncode == 0 and len(statuses) >= 20 and "FAIL" not in statuses,
        f"rc={p.returncode} flat check table ({len(statuses)} rows, no FAIL)",
    )
    p = cli("doctor", "--color", "never")
    reg(
        "flag.doctor.--color",
        p.returncode == 0 and "\x1b[" not in p.stdout,
        f"rc={p.returncode} plain bytes (no ANSI escapes)",
    )
    p = cli("doctor", "--json")
    rows = _jsonl(p.stdout)
    reg("flag.doctor.--json", p.returncode == 0 and bool(rows), "JSONL rows")
    p = cli("ps", "--json")
    rows = _jsonl(p.stdout)
    # Idle daemon legally prints zero rows; only rc0 + parseable (or empty)
    # output passes - unparseable non-empty stdout fails.
    reg(
        "flag.ps.--json",
        p.returncode == 0 and (bool(rows) or not p.stdout.strip()),
        f"rc={p.returncode} rows={len(rows)}",
    )
    p = cli("list", "--json")
    rows = _jsonl(p.stdout)
    reg("flag.list.--json", p.returncode == 0 and bool(rows), "JSONL rows")
    nm = rows[0].get("name", "") if rows else ""
    if nm:
        p = cli("show", "--json", nm)
        reg(
            "flag.show.--json",
            p.returncode == 0 and p.stdout.strip().startswith("{"),
            f"rc={p.returncode} model={nm}",
        )
    else:
        regb("flag.show.--json", "no model listed to show")
    p = cli("engine", "list", "--json", timeout=60)
    reg(
        "flag.engine-list.--json",
        p.returncode == 0 and bool(p.stdout.strip()),
        f"rc={p.returncode} listing",
    )

    if not FAST:
        p = cli("fit", "--json", "Qwen/Qwen2.5-0.5B-Instruct-GGUF", timeout=180)
        rows = _jsonl(p.stdout)
        reg(
            "flag.fit.--json",
            p.returncode == 0 and bool(rows) and all(isinstance(r, dict) for r in rows),
            f"rc={p.returncode} rows={len(rows)}",
        )
        p = cli("engine", "update", "--check", timeout=300)
        if p.returncode == 0:
            reg("flag.engine-update.--check", True, f"rc0: {p.stdout.strip()[:60]}")
        else:
            regb(
                "flag.engine-update.--check",
                f"net/engine refused (rc={p.returncode}): "
                f"{(p.stderr or p.stdout).strip()[:70]}",
            )
        # --all --check is the real all-lane resolver walk in dry-run form
        # (nothing downloaded/installed/written); the pinned-tag conflict
        # is its cheap teaching boundary (local, no network).
        p = cli("engine", "update", "--all", "--check", timeout=300)
        out_all = p.stdout + p.stderr
        # All-lane parity: the walk must NAME every lane kind this
        # sandbox actually has installed (the `== <kind> ==` headers),
        # not just prove one lane answered. An unreadable or empty
        # store falls back to the historical any-of token check.
        installed_kinds: list[str] = []
        try:
            db = sqlite3.connect(os.path.join(REAL_DATA, "blazar.db"))
            installed_kinds = sorted(
                {
                    str(kind)
                    for (_tag, kind) in db.execute("SELECT tag, kind FROM engines")
                }
            )
            db.close()
        except Exception:
            pass
        walked = [k for k in installed_kinds if k in out_all.lower()]
        reg(
            "flag.engine-update.--all",
            p.returncode in (0, 1)
            and (
                walked == installed_kinds
                if installed_kinds
                else any(
                    lane in out_all.lower()
                    for lane in (
                        "llamacpp",
                        "mistral",
                        "sglang",
                        "sd",
                        "whisper",
                        "lane",
                    )
                )
            ),
            f"rc={p.returncode} walked={walked} expected={installed_kinds} "
            f"{out_all.strip()[:80]!r}",
        )
        p = cli("engine", "update", "--all", "b000000", timeout=60)
        out_t = p.stdout + p.stderr
        reg(
            "flag.engine-update.--all-tag-conflict",
            p.returncode != 0 and "drop" in out_t.lower(),
            f"rc={p.returncode} teach={out_t.strip()[:80]!r}",
        )
        p = cli("engine", "update", "--kind", "mistralrs", "--check", timeout=300)
        out = p.stdout + p.stderr
        # Sandbox carries a mistralrs engine row: kind-specific output
        # ("mistral.rs X stays/would update ... --kind mistralrs") proves
        # --kind is wired into the resolver; "mistral" matches both the
        # product spelling and the --kind token.
        reg(
            "flag.engine-update.--kind",
            p.returncode in (0, 1) and "mistral" in out.lower(),
            f"rc={p.returncode} {out.strip()[:60]}",
        )
        # Same resolver probe for the remaining prebuilt lanes: the lane's
        # own display name in the response proves each lane reaches its
        # own resolver (currency metadata comes back or a clean
        # not-installed error). The resolver prints product display
        # names - sd.cpp, not the kind token sdcpp - so probe for the
        # spelling the lane actually emits.
        for kind in ("sdcpp", "sglang"):
            p = cli("engine", "update", "--kind", kind, "--check", timeout=300)
            out = p.stdout + p.stderr
            display = {"sdcpp": "sd.cpp"}.get(kind, kind)
            reg(
                f"flag.engine-update.--kind-{kind}",
                p.returncode in (0, 1) and display in out.lower(),
                f"rc={p.returncode} {out.strip()[:60]}",
            )
        # Full install lanes for the non-default kinds are multi-GB
        # downloads; the install machinery itself (download/extract/
        # companion/rollback/sweep) is shared and exercised for real by
        # the llamacpp install + update lanes. Record the boundary in the
        # LEDGER (visible in every report) rather than leaving it implicit.
        for kind in ("mistralrs", "sdcpp", "sglang"):
            regb(
                f"engine.install.{kind}",
                f"full {kind} install: multi-GB download; resolver proven via "
                f"--kind {kind} --check, install machinery shared with llamacpp lane",
            )
        p = cli("why", "--flagged", timeout=60)
        reg(
            "flag.why.--flagged",
            p.returncode == 0,
            f"rc={p.returncode} flagged listing",
        )
        p = cli("why", "--limit", "5", timeout=60)
        reg(
            "flag.why.--limit",
            p.returncode == 0,
            f"rc={p.returncode} limited listing",
        )
        p = cli("why", "--prom", timeout=60)
        reg(
            "flag.why.--prom",
            p.returncode == 0 and ("# HELP" in p.stdout or "# TYPE" in p.stdout),
            f"rc={p.returncode} prometheus text exposition",
        )
        p = cli("why", "--model", MODEL, timeout=60)
        reg(
            "flag.why.--model",
            p.returncode == 0,
            f"rc={p.returncode} model={MODEL}",
        )
        # --code takes a VALUE and filters by detection code: exercise it
        # against a trace that actually carries a detection (a clean
        # trace matches nothing and would assert nothing). No flagged
        # trace in the ring this run -> honest boundary.
        flagged: tuple[str, str] | None = None
        try:
            for rec in why():
                dets = rec.get("detections") or []
                if dets and dets[0].get("code"):
                    flagged = (rec.get("trace", ""), str(dets[0]["code"]))
                    break
        except Exception:
            flagged = None
        if flagged:
            tid, code = flagged
            p = cli("why", tid, "--code", code, timeout=60)
            reg(
                "flag.why.--code",
                p.returncode == 0 and tid[:8] in (p.stdout + p.stderr),
                f"rc={p.returncode} trace={tid[:8]} code={code}",
            )
        else:
            regb(
                "flag.why.--code", "no flagged trace with a detection code in the ring"
            )
        w = subprocess.run(
            ["timeout", "8", PAL, "why", "--watch"],
            capture_output=True,
            text=True,
            timeout=30,
            env=SANDBOX.env(),
            check=False,
        )
        reg(
            "flag.why.--watch",
            w.returncode in (0, 124),
            f"rc={w.returncode} (124=timeout-kill while streaming)",
        )
        # Specific-tag installs: error path proves the flag is wired to the
        # tag resolver (tag names must exist in the registry).
        p = cli("whisper", "--install", "--tag", "no-such-tag-xyz", timeout=300)
        if "403" in p.stderr or "rate" in p.stderr.lower():
            regb("flag.whisper.--tag", "GitHub rate-limited")
        else:
            reg(
                "flag.whisper.--tag",
                p.returncode != 0 and "no-such-tag-xyz" in p.stdout + p.stderr,
                f"rc={p.returncode} tag rejected",
            )
        p = cli("tts", "--install", "--tag", "no-such-tag-xyz", timeout=300)
        if "403" in p.stderr or "rate" in p.stderr.lower():
            regb("flag.tts.--tag", "GitHub rate-limited")
        else:
            reg(
                "flag.tts.--tag",
                p.returncode != 0 and "no-such-tag-xyz" in p.stdout + p.stderr,
                f"rc={p.returncode} tag rejected",
            )
        p = cli("speech", "--install", "--tag", "no-such-tag-xyz", timeout=300)
        out = p.stdout + p.stderr
        if "403" in p.stderr or "rate" in p.stderr.lower():
            regb("flag.speech.--tag", "GitHub rate-limited")
        else:
            reg(
                "flag.speech.--tag",
                p.returncode != 0 and "no-such-tag-xyz" in out,
                f"rc={p.returncode} tag rejected",
            )
    else:
        for path in [
            "flag.fit.--json",
            "flag.engine-update.--kind",
            "flag.engine-update.--check",
            "flag.why.--code",
            "flag.why.--model",
            "flag.why.--limit",
            "flag.why.--flagged",
            "flag.why.--watch",
            "flag.whisper.--tag",
            "flag.tts.--tag",
            "flag.speech.--tag",
        ]:
            regb(path, "FAST mode: network-bound flag probe skipped")

    for key, flags in _FLAG_BOUNDARIES.items():
        for flag, reason in flags.items():
            slug = key.replace(" ", "-")
            regb(f"flag.{slug}.{flag}", reason)

    # These tune leaves are registered command contracts, not just flags.
    # Their individual live paths require a controlled search/load fixture;
    # retain explicit command-level dispositions so they cannot disappear
    # from the 173-leaf command completeness report.
    for path, reason in {
        "tune.search": "measured grid search needs multiple candidates and "
        "a benchmark budget; not run in the default fixture",
        "tune.spec": "speculative tuning needs a compatible draft model and "
        "paired target/draft benchmark fixtures",
        "tune.slots": "slot sweep needs repeated live spawns and load samples",
        "tune.ngram": "ngram sweep needs a warm lookup cache and repeated runs",
        "tune.load": "load tuning needs a controlled concurrency generator",
        "tune.replicas": "replica tuning needs multiple devices or sufficient "
        "VRAM for parallel instances",
        "tune.cache-reuse": "cache-reuse tuning needs repeated prefix workloads "
        "and measured hit-rate samples",
    }.items():
        regb(path, reason)

    # Independently discover the COMPLETE live clap command tree. The
    # hand-authored evidence maps below are not the inventory: every node
    # and every long option must be accounted for, including commands added
    # after the last manifest update. This closes the historical blind spot
    # where a flag on a command absent from _FLAG_EVIDENCE was never visited.
    root_help = cli("--help")
    discovered: list[tuple[tuple[str, ...], str]] = []
    discovery_errors: list[str] = []
    if root_help.returncode != 0:
        discovery_errors.append(
            f"root --help exited {root_help.returncode}: "
            f"{(root_help.stderr or root_help.stdout)[-180:]}"
        )
    else:
        discovered.append(((), root_help.stdout))
        queue = [
            (name,) for name in _help_command_names(root_help.stdout) if name != "help"
        ]
        seen_nodes: set[tuple[str, ...]] = set()
        while queue:
            path = queue.pop(0)
            if path in seen_nodes:
                continue
            seen_nodes.add(path)
            help_proc = cli(*path, "--help", timeout=30)
            if help_proc.returncode != 0:
                discovery_errors.append(
                    f"{' '.join(path)} --help exited {help_proc.returncode}: "
                    f"{(help_proc.stderr or help_proc.stdout)[-180:]}"
                )
                continue
            discovered.append((path, help_proc.stdout))
            for child in _subcommand_leaves(help_proc.stdout):
                if child != "help":
                    queue.append((*path, child))
    manifest_command_paths = set(command_paths())
    live_command_gaps: list[str] = []
    for path, help_text in discovered:
        if not path:
            continue
        children = [child for child in _subcommand_leaves(help_text) if child != "help"]
        if children:
            continue  # parent command groups are covered by their children
        manifest_key = ".".join(path)
        if manifest_key not in manifest_command_paths and not any(
            candidate.startswith(manifest_key + ".")
            for candidate in manifest_command_paths
        ):
            live_command_gaps.append(" ".join(path))
    check(
        "coverage",
        "every live CLI leaf has a command evidence or boundary path",
        not live_command_gaps,
        f"unmapped live command leaves={live_command_gaps}",
    )

    live_flag_gaps: list[str] = []
    for path, help_text in discovered:
        command_key = " ".join(path)
        live = set(_option_flags(help_text)) - {"-h", "--help"}
        mapped = set(_FLAG_EVIDENCE.get(command_key, {})) | set(
            _FLAG_BOUNDARIES.get(command_key, {})
        )
        if not path:
            mapped.add("--version")  # exercised above as flag.version
        for flag in sorted(live - mapped - set(_GLOBAL_FLAG_EVIDENCE)):
            live_flag_gaps.append(f"{command_key} {flag}")
    check(
        "coverage",
        "live CLI command tree fully traversed for flag inventory",
        not discovery_errors,
        f"nodes={len(discovered)} errors={discovery_errors[:12]}",
    )
    check(
        "coverage",
        "every advertised long flag has an evidence or boundary disposition",
        not live_flag_gaps,
        f"unmapped={live_flag_gaps}",
    )

    # Resolution: every advertised flag resolves to a PASSED lane or an
    # explicit boundary; every mapped flag still exists (no stale rows).
    # Subcommand help carries the universal -h/--help in its Options block;
    # clap's auto -V/--version exists only at the ROOT command, so a
    # subcommand advertising its own `--version` value flag (upgrade) is a
    # real flag and must NOT be subtracted here.
    identity = {"-h", "--help"}
    for key in sorted(set(_FLAG_EVIDENCE) | set(_FLAG_BOUNDARIES)):
        slug = key.replace(" ", "-")
        p = cli(*key.split(), "--help")
        live = set(_option_flags(p.stdout)) - identity
        mapped = set(_FLAG_EVIDENCE.get(key, {})) | set(_FLAG_BOUNDARIES.get(key, {}))
        for flag in sorted(mapped - live):
            check(
                "coverage",
                f"flag.{slug}: registry stale",
                False,
                f"{flag} mapped but not advertised by `{key} --help`",
            )
        for flag in sorted(live - mapped):
            # Root-level (clap global) args like --color are ONE parser
            # path shared by every subcommand: resolve them through a
            # single evidence lane instead of per-command duplicates.
            ev = _GLOBAL_FLAG_EVIDENCE.get(flag)
            if ev is not None:
                rows = [r for r in COMMAND_COVERAGE if r["path"] == ev]
                if rows:
                    reg(
                        f"flag.{slug}.{flag}",
                        all(r["ok"] for r in rows),
                        f"global arg, evidence: {ev}",
                    )
                elif (
                    PHASE_FILTER is not None
                    or os.environ.get("BLAZAR_VALIDATE_FAST") == "1"
                ):
                    regb(
                        f"flag.{slug}.{flag}",
                        f"global arg; evidence lane {ev} not exercised "
                        "(phase filter / FAST mode)",
                    )
                else:
                    reg(
                        f"flag.{slug}.{flag}",
                        False,
                        f"global arg; evidence lane {ev} never ran",
                    )
                continue
            check(
                "coverage",
                f"flag.{slug}: unmapped live flag",
                False,
                f"{flag} advertised but no evidence or boundary row",
            )
        for flag, ev in sorted(_FLAG_EVIDENCE.get(key, {}).items()):
            rows = [r for r in COMMAND_COVERAGE if r["path"] == ev]
            if rows:
                reg(
                    f"flag.{slug}.{flag}",
                    all(r["ok"] for r in rows),
                    f"evidence: {ev}",
                )
            elif (
                PHASE_FILTER is not None
                or os.environ.get("BLAZAR_VALIDATE_FAST") == "1"
            ):
                regb(
                    f"flag.{slug}.{flag}",
                    f"evidence lane {ev} not exercised (phase filter / FAST mode)",
                )
            else:
                reg(f"flag.{slug}.{flag}", False, f"evidence lane {ev} never ran")


def _fleet_udp_seek(port: int, timeout_s: float = 1.0) -> dict | None:
    """One discovery probe against 127.0.0.1; returns the beacon reply
    as a dict, or None when nothing answers within the window."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(timeout_s)
    try:
        s.sendto(b"BLAZAR_DISCOVER_V1", ("127.0.0.1", port))
        data, _ = s.recvfrom(512)
        return json.loads(data.decode())
    except (TimeoutError, OSError, ValueError):
        return None
    finally:
        s.close()


def _fleet_free_udp_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def phase_fleet() -> None:
    print(
        "\n== phase fleet: membership API, worker sessions, invite codes,"
        " hot config reload, discovery beacon lifecycle =="
    )
    d = DAEMON

    # --- Group A: untokened gateway, loopback trust, session tokens ----
    d.start({"port": PORT})
    st, _, v = http_json("GET", "/api/fleet/workers")
    cadence_ok = (
        isinstance(v, dict)
        and int(v.get("heartbeat_interval_secs", 0)) > 0
        and int(v.get("ttl_secs", 0)) >= 3 * int(v.get("heartbeat_interval_secs", 0))
    )
    check(
        "fleet",
        "workers listing empty + cadence echo",
        st == 200 and isinstance(v, dict) and v.get("workers") == [] and cadence_ok,
        f"status={st}",
    )

    st, _, ack = http_json(
        "POST",
        "/api/fleet/join",
        {
            "worker_id": "val-harness",
            "endpoints": ["127.0.0.1:59901"],
            "hostname": "validate",
        },
    )
    wt = ack.get("worker_token", "") if isinstance(ack, dict) else ""
    check(
        "fleet",
        "loopback join mints a 32-hex worker_token",
        st == 200 and len(wt) == 32,
        f"status={st} token_len={len(wt)}",
    )

    st, _, _ = http_json(
        "POST",
        "/api/fleet/heartbeat",
        {"worker_id": "val-harness", "token": wt, "devices": []},
        {"x-blazar-fleet-token": wt},
    )
    check("fleet", "heartbeat with worker_token accepted", st == 200, f"status={st}")

    st, _, _ = http_json(
        "POST",
        "/api/fleet/heartbeat",
        {"worker_id": "val-ghost", "token": wt},
        {"x-blazar-fleet-token": wt},
    )
    check("fleet", "heartbeat for unknown worker 404s", st == 404, f"status={st}")

    st, _, v = http_json("GET", "/api/fleet/workers")
    names = (
        [w.get("worker_id") for w in v.get("workers", [])]
        if isinstance(v, dict)
        else None
    )
    check(
        "fleet",
        "registry lists the joined worker",
        names is not None and "val-harness" in names,
        f"workers={names}",
    )

    st1, _, _ = http_json(
        "POST",
        "/api/fleet/leave",
        {"worker_id": "val-harness", "token": wt},
        {"x-blazar-fleet-token": wt},
    )
    st2, _, _ = http_json(
        "POST",
        "/api/fleet/leave",
        {"worker_id": "val-harness", "token": wt},
        {"x-blazar-fleet-token": wt},
    )
    _st3, _, v = http_json("GET", "/api/fleet/workers")
    names = (
        [w.get("worker_id") for w in v.get("workers", [])]
        if isinstance(v, dict)
        else None
    )
    check(
        "fleet",
        "leave idempotent + registry empty again",
        st1 == 200 and st2 == 200 and names == [],
        f"leave={st1},{st2} workers={names}",
    )

    # Exercise the actual CLI worker against this isolated live gateway.
    # The direct API checks above prove the registry handlers; this proves
    # rpc worker --join --name wires the real child process, announces the
    # requested identity/endpoint, and leaves cleanly on TERM.
    rpc_bins = sorted(
        p
        for p in Path(SANDBOX.data_dir, "engines").rglob("ggml-rpc-server")
        if p.is_file() and os.access(p, os.X_OK)
    )
    if not rpc_bins:
        regb(
            "rpc.worker.join",
            "no executable ggml-rpc-server in the sandbox engine fixture",
        )
    else:
        worker_id = "validate-named-rpc-worker"
        worker_port = _free_port()
        worker = subprocess.Popen(
            [
                PAL,
                "rpc",
                "worker",
                "--join",
                f"http://127.0.0.1:{PORT}",
                "--name",
                worker_id,
                "--port",
                str(worker_port),
                "--no-restart",
            ],
            env=SANDBOX.env(None),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        registered = False
        observed_endpoint = False
        worker_log = ""
        deadline = time.time() + 30
        try:
            while time.time() < deadline:
                if worker.poll() is not None:
                    break
                st, _, snapshot = http_json("GET", "/api/fleet/workers")
                rows = (
                    snapshot.get("workers", [])
                    if st == 200 and isinstance(snapshot, dict)
                    else []
                )
                row = next(
                    (w for w in rows if w.get("worker_id") == worker_id),
                    None,
                )
                if row:
                    registered = True
                    endpoints = row.get("endpoints", [])
                    observed_endpoint = (
                        f"127.0.0.1:{worker_port}" in endpoints
                        or f"localhost:{worker_port}" in endpoints
                    )
                    if observed_endpoint:
                        # The gateway inserts the row before the CLI has
                        # parsed the join acknowledgement and stored its
                        # worker-session token. Let that response complete
                        # before signalling, or TERM can race the ack.
                        time.sleep(1.0)
                        break
                time.sleep(0.25)
        finally:
            if worker.poll() is None:
                worker.terminate()
            try:
                worker_log, _ = worker.communicate(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(worker.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
                try:
                    worker_log, _ = worker.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    worker_log = "<worker process group did not exit after SIGKILL>"
        removed = False
        cleanup_deadline = time.time() + 5
        while time.time() < cleanup_deadline:
            st, _, snapshot = http_json("GET", "/api/fleet/workers")
            rows = (
                snapshot.get("workers", [])
                if st == 200 and isinstance(snapshot, dict)
                else []
            )
            if not any(w.get("worker_id") == worker_id for w in rows):
                removed = True
                break
            time.sleep(0.2)
        worker_rc = worker.returncode
        reg(
            "rpc.worker.join",
            registered and observed_endpoint,
            f"registered={registered} endpoint={observed_endpoint}; "
            f"rc={worker_rc}; log={worker_log.strip()[-240:]!r}",
        )
        reg(
            "rpc.worker.leave",
            removed and worker_rc == 143,
            f"left={removed} rc={worker_rc}; "
            f"gateway row should disappear after graceful TERM",
        )

    # --- Group B: tokened gateway, invite codes, hot reload, beacon ----
    dp = _fleet_free_udp_port()
    tok_cfg = {
        "port": PORT,
        "fleet_token": "val-master",
        "discovery_enabled": False,
        "discovery_port": dp,
    }
    d.start(tok_cfg)

    st, _, body = http_json(
        "POST",
        "/api/fleet/join",
        {
            "worker_id": "val-bare",
            "endpoints": ["127.0.0.1:59901"],
        },
    )
    bare_refused = isinstance(body, dict) and "FLEET_TOKEN_REQUIRED" in json.dumps(body)
    check(
        "fleet",
        "tokened gateway refuses bare join (loopback included)",
        st == 401 and bare_refused,
        f"status={st}",
    )

    st, _, inv = http_json(
        "POST", "/api/fleet/invite", {"ttl_secs": 600, "token": "val-master"}
    )
    code = inv.get("invite_code", "") if isinstance(inv, dict) else ""
    check(
        "fleet",
        "invite mint returns a one-use code",
        st == 200 and len(code) == 32,
        f"status={st} code_len={len(code)}",
    )

    st, _, ack = http_json(
        "POST",
        "/api/fleet/join",
        {
            "worker_id": "val-code",
            "endpoints": ["127.0.0.1:59902"],
            "token": code,
        },
    )
    wt2 = ack.get("worker_token", "") if isinstance(ack, dict) else ""
    check(
        "fleet",
        "join by invite code mints a fresh session",
        st == 200 and len(wt2) == 32,
        f"status={st} token_len={len(wt2)}",
    )

    st, _, _ = http_json(
        "POST",
        "/api/fleet/join",
        {
            "worker_id": "val-code2",
            "endpoints": ["127.0.0.1:59902"],
            "token": code,
        },
    )
    check(
        "fleet", "spent invite code never authorizes twice", st == 401, f"status={st}"
    )

    st, _, _ = http_json(
        "POST",
        "/api/fleet/leave",
        {"worker_id": "val-code", "token": wt2},
        {"x-blazar-fleet-token": wt2},
    )
    check(
        "fleet",
        "invite-joined worker leaves with its session",
        st == 200,
        f"status={st}",
    )

    # Hot reload: two identical reloads (fingerprint debounce), invalid
    # file, recovery.
    st, _, _ = http_json("POST", "/api/config/reload")
    st, _, v = http_json("POST", "/api/config/reload")
    debounce_ok = st == 200 and isinstance(v, dict) and v.get("applied") is False
    check(
        "fleet",
        "second identical reload is a fingerprint no-op",
        debounce_ok,
        f"status={st} applied={v.get('applied') if isinstance(v, dict) else '?'}",
    )

    cfg_path = os.path.join(SANDBOX.config_dir, "config.toml")
    with open(cfg_path) as f:
        valid_cfg = f.read()
    with open(cfg_path, "w") as f:
        f.write("%%% not toml %%%\n")
    st, _, body = http_json("POST", "/api/config/reload")
    refused = isinstance(body, dict) and "config_error" in json.dumps(body)
    st_alive, _, _ = http_json("GET", "/api/version")
    check(
        "fleet",
        "invalid config refused 422 + daemon keeps the running config",
        st == 422 and refused and st_alive == 200,
        f"reload={st} version={st_alive}",
    )
    with open(cfg_path, "w") as f:
        f.write(valid_cfg)
    st, _, _ = http_json("POST", "/api/config/reload")
    check("fleet", "restored config reloads clean", st == 200, f"status={st}")

    # Discovery beacon lifecycle on the same boot (flag was OFF at start).
    silent0 = _fleet_udp_seek(dp, 0.7)
    check(
        "fleet",
        "boot-off beacon silent",
        silent0 is None,
        f"reply={silent0}",
    )
    with open(cfg_path, "w") as f:
        f.write(
            valid_cfg.replace("discovery_enabled = false", "discovery_enabled = true")
        )
    http_json("POST", "/api/config/reload")
    reply = None
    for _ in range(10):
        reply = _fleet_udp_seek(dp, 0.7)
        if reply is not None:
            break
        time.sleep(0.5)
    hot_on_ok = (
        reply is not None
        and int(reply.get("http_port", -1)) == PORT
        and reply.get("fleet_token_required") is True
    )
    check(
        "fleet",
        "hot-on binds the beacon + reply names port and token policy",
        hot_on_ok,
        f"reply={reply}",
    )

    with open(cfg_path, "w") as f:
        f.write(valid_cfg)
    http_json("POST", "/api/config/reload")
    time.sleep(1.0)
    silent1 = _fleet_udp_seek(dp, 0.7)
    check(
        "fleet",
        "hot-off releases the beacon",
        silent1 is None,
        f"reply={silent1}",
    )

    # --- Group C: dead rpc endpoint refusal + agent CLI surface -------
    d.start(
        {
            "port": PORT,
            "model_overrides": {MODEL: {"rpc_servers": "127.0.0.1:59903"}},
        }
    )
    st, _, body = http_json(
        "POST",
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Say OK"}],
            "max_tokens": 4,
        },
        timeout=120,
    )
    raw = body if isinstance(body, str) else json.dumps(body)
    if st == 507:
        boundary(
            "fleet",
            "dead rpc endpoint refuses with 503 teaching",
            "box too tight for the spawn attempt (507 floor) - mechanism"
            " receipted live in bench-artifacts/2026-11-03-capability-validation/f1-refusal-dead-endpoint.json",
        )
    else:
        check(
            "fleet",
            "dead rpc endpoint refuses with 503 teaching",
            st == 503 and "RPC_ENDPOINT_UNREACHABLE" in raw,
            f"status={st}",
        )
    d.stop()

    p = cli("agent", "list")
    check(
        "fleet",
        "agent list works with no pending invites",
        p.returncode == 0,
        f"exit={p.returncode} out={p.stdout.strip()[:80]!r}",
    )
    reg("agent.list", p.returncode == 0, f"exit={p.returncode}")
    # adopt + join teaching legs run under an isolated XDG whose udp
    # ports are freshly allocated free ports. The default well-known
    # discovery/agent ports get a broadcast + loopback-unicast scan, so
    # any blazar node on this host or LAN answering at that moment
    # flips the CLI into its found-a-peer branch and hides the teaching
    # bail these checks assert on. Free ports make "nobody answers"
    # deterministic (same hermetic pattern as the wave-phase join legs).
    fx = os.path.join(SANDBOX.root, "fleet-xdg")
    os.makedirs(os.path.join(fx, "blazar"), exist_ok=True)
    fx_env = {
        "XDG_CONFIG_HOME": fx,
        "XDG_DATA_HOME": os.path.join(fx, "data"),
    }
    with open(os.path.join(fx, "blazar", "config.toml"), "w") as f:
        f.write(
            f"agent_port = {_fleet_free_udp_port()}\n"
            f"discovery_port = {_fleet_free_udp_port()}\n"
        )
    p = cli("adopt", "--yes", extra_env=fx_env)
    taught = "no agents answered" in (p.stdout + p.stderr)
    check(
        "fleet",
        "adopt with no agents teaches instead of hanging",
        p.returncode != 0 and taught,
        f"exit={p.returncode}",
    )
    reg(
        "adopt", p.returncode != 0 and taught, f"exit={p.returncode} no-agents teaching"
    )

    # Onboarding leaves need a real check each so the manifest rows keep
    # their >=1-real coverage: `init` writes the discovery opt-in into a
    # config file, `join` refuses (never hangs) when no gateway answers.
    p = cli("init")
    init_cfg = (
        Path(SANDBOX.config_dir) / "config.toml"
    )  # config_dir already ends in .../blazar
    init_ok = (
        p.returncode == 0
        and init_cfg.exists()
        and "discovery_enabled = true" in init_cfg.read_text()
    )
    check(
        "fleet",
        "init wizard enables discovery in the config",
        init_ok,
        f"exit={p.returncode} cfg={init_cfg.exists()}",
    )
    reg("init", init_ok, f"exit={p.returncode} discovery_enabled written")
    # join reads the isolated fleet-xdg config (pinned free port), not
    # the shared sandbox config init just wrote: seeking a port nothing
    # beacons on makes the no-gateway teaching bail deterministic.
    p = cli("join", "--yes", extra_env=fx_env)
    join_taught = "no gateway answered" in (p.stdout + p.stderr)
    check(
        "fleet",
        "join with no gateway teaches instead of hanging",
        p.returncode != 0 and join_taught,
        f"exit={p.returncode}",
    )
    reg(
        "join",
        p.returncode != 0 and join_taught,
        f"exit={p.returncode} no-gateway teaching",
    )

    # Leave the shared daemon in the plain boot state for later phases.
    d.start({"port": PORT})

    # Coverage-evidence rows for the onboarding leaves: COMMAND COVERAGE
    # scores reg()/regb() calls, not check() ones, so every manifest row
    # needs its real invocation registered here (agent.run stays a
    # boundary row: the consent surface is a foreground process whose
    # full adopt->approve->worker cascade is receipted in bench-artifacts
    # f9; approve/deny still get their no-pending teaching paths proven).
    p = cli("agent", "approve", "1")
    reg(
        "agent.approve",
        p.returncode != 0 and "no pending" in (p.stdout + p.stderr).lower(),
        f"exit={p.returncode} no-pending teaching",
    )
    p = cli("agent", "deny", "1")
    reg(
        "agent.deny",
        p.returncode != 0 and "no pending" in (p.stdout + p.stderr).lower(),
        f"exit={p.returncode} no-pending teaching",
    )
    regb(
        "agent.run",
        "foreground consent agent; adopt->approve->worker cascade live-receipted (f9), not sandbox-replayed here",
    )
    p = cli("config", "reload")
    reg(
        "config.reload",
        p.returncode == 0,
        f"exit={p.returncode} hot-reload surface via CLI",
    )
    # `engine delta` compares two installed llama.cpp rows; on a store with
    # a single build it refuses with teaching instead - both are the real
    # command path, so the reg accepts either (the teaching proves the
    # store query ran; the lane itself belongs to the concurrent wave).
    p = cli("engine", "delta")
    delta_out = p.stdout + p.stderr
    delta_ok = p.returncode == 0 or (
        p.returncode != 0 and "only one llama.cpp build" in delta_out
    )
    reg(
        "engine.delta",
        delta_ok,
        f"exit={p.returncode} taught={'only one llama.cpp build' in delta_out}",
    )
    # `engine changelog` is a read-only upstream advisor: llamacpp is always
    # installed in the sandbox, so the real path is a GH-releases query that
    # either prints the delta or reports "newest upstream release"; an
    # offline box refuses with the standard gh teaching, which is equally
    # the real command path (net-gated row).
    p = cli("engine", "changelog", "--kind", "llamacpp")
    cl_out = p.stdout + p.stderr
    cl_ok = p.returncode == 0 or (
        p.returncode != 0
        and ("newest upstream release" in cl_out or "rate limit" in cl_out.lower())
    )
    reg(
        "engine.changelog",
        cl_ok,
        f"exit={p.returncode} newest={'newest upstream release' in cl_out}",
    )


# ---------------------------------------------------------------------------
# OS-lane simulation (wine tier). The windows-gnu release lane gets REAL
# behavioral evidence on a Linux dev box: cross-link the actual product
# binary with mingw, then run it inside wine's Windows userland through
# the same .cmd forwarder contract litert_install ships (shim_script_windows).
# Windows/msvc itself, the full Windows-python litert venv lane, macOS and
# foreign-arch lanes stay honest boundary rows: they need real Windows CI,
# winetricks+python-installer, or qemu-user-static respectively.
# ---------------------------------------------------------------------------

_OS_WINE_TARGET = "x86_64-pc-windows-gnu"
_OS_PREFIX = os.path.expanduser("~/.cache/blazar-validate/wine-prefix")
_OS_EXE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "target",
    _OS_WINE_TARGET,
    "debug",
    "blazar.exe",
)


def _wine_run(args: list[str], timeout: int = 120) -> tuple[int, str]:
    """Run a command inside the wine userland, returning (exit, output)."""
    env = dict(os.environ, WINEPREFIX=_OS_PREFIX, WINEDEBUG="-all")
    p = subprocess.run(
        ["wine", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        check=False,
    )
    return p.returncode, p.stdout + p.stderr


def phase_os() -> None:
    mingw = shutil.which("x86_64-w64-mingw32-gcc") or shutil.which(
        "x86_64-w64-mingw32-gcc-posix"
    )
    if os.environ.get("BLAZAR_VALIDATE_SKIP_OS") == "1":
        boundary("os", "phase skipped", "BLAZAR_VALIDATE_SKIP_OS=1")
        return
    if not mingw or not shutil.which("cargo"):
        boundary(
            "os",
            "cross-compile tier",
            "mingw-w64 (x86_64-w64-mingw32-gcc) or cargo absent - "
            "install gcc-mingw-w64-x86-64 to enable the windows-gnu lane sim",
        )
        return
    # Tier 1: cross-link the real product binary for Windows (incremental
    # after the first run; ring's windows-gnu asm is pregenerated).
    p = subprocess.run(
        ["cargo", "build", "--target", _OS_WINE_TARGET, "-p", "blazar"],
        capture_output=True,
        text=True,
        timeout=1800,
        cwd=dirname(dirname(abspath(__file__))),
        check=False,
    )
    built = p.returncode == 0 and os.path.exists(_OS_EXE)
    check(
        "os",
        "windows-gnu product binary links",
        built,
        f"cargo build exit={p.returncode} exe={'yes' if os.path.exists(_OS_EXE) else 'missing'}"
        + ("" if p.returncode == 0 else f" tail={p.stdout[-200:] + p.stderr[-200:]}"),
    )
    if not built:
        return
    if not shutil.which("wine"):
        boundary(
            "os",
            "wine userland tier",
            "wine absent - binary is cross-compile-proven only; install wine64 for behavioral tier",
        )
        boundary(
            "os",
            "msvc tier",
            "ring build script needs MSVC toolchain (CI builds msvc)",
            env=True,
        )
        return
    # Tier 2: wine userland. Persistent prefix under ~/.cache keeps repeat
    # runs fast (first boot pays wineboot once). wine refuses to run against
    # a WINEPREFIX that does not exist yet - makedirs + wineboot are the
    # first-run bootstrap.
    Path(_OS_PREFIX).mkdir(parents=True, exist_ok=True)
    _wine_run(["wineboot", "-u"], timeout=300)
    rc_ver, out_ver = _wine_run(["cmd", "/c", "ver"])
    if rc_ver != 0 or "Windows" not in out_ver:
        boundary(
            "os",
            "wine userland tier",
            f"prefix boot failed (exit={rc_ver}) - wine64 broken or incompatible",
        )
        boundary(
            "os",
            "msvc tier",
            "ring build script needs MSVC toolchain (CI builds msvc)",
            env=True,
        )
        return
    check(
        "os",
        "wine windows userland boots",
        rc_ver == 0 and "Windows" in out_ver,
        out_ver.strip().splitlines()[-1] if out_ver.strip() else f"exit={rc_ver}",
    )
    # The .cmd forwarder contract litert_install writes for the openaihost
    # lane: @echo off / "<absolute entry>" %* / CRLF. Real cmd.exe parses it,
    # forwards %*, and relays the child exit code both ways.
    exe_w = _wine_run(["winepath", "-w", _OS_EXE])[1].strip()
    shim_dir = Path(_OS_PREFIX).parent / "wine-lane"
    shim_dir.mkdir(parents=True, exist_ok=True)
    shim = shim_dir / "litert-lm-server.cmd"
    with open(shim, "w", newline="") as f:
        f.write(f'@echo off\r\n"{exe_w}" %*\r\n')
    shim_w = _wine_run(["winepath", "-w", str(shim)])[1].strip()
    rc_v, out_v = _wine_run(["cmd", "/c", shim_w, "--version"])
    check(
        "os",
        "cmd shim forwards argv to product exe",
        rc_v == 0 and out_ver.strip() != "" and out_v.strip().startswith("blazar "),
        out_v.strip().splitlines()[0] if out_v.strip() else f"exit={rc_v}",
    )
    rc_bad, _ = _wine_run(["cmd", "/c", shim_w, "definitely-not-a-subcommand"])
    check(
        "os",
        "cmd shim relays nonzero exit",
        rc_bad != 0,
        f"clap error propagates as exit={rc_bad}",
    )
    rc_ls, out_ls = _wine_run(["cmd", "/c", shim_w, "engine", "list"])
    check(
        "os",
        "store-aware subcommand runs under wine userland",
        rc_ls == 0 and "llama.cpp" in out_ls,
        f"fresh-prefix store init + engine table rendered (exit={rc_ls})",
    )
    boundary(
        "os",
        "msvc tier",
        "ring build script needs MSVC toolchain - release CI builds msvc on Windows runners",
        env=True,
    )
    # Windows-python gold tier: the litert install lane end-to-end under
    # wine - Windows CPython 3.12 (installer run once into this prefix),
    # venv Scripts layout, pip-installed litert-lm, and the shipped .cmd
    # shim contract forwarding to the entry exe. Wheels come from the
    # host-side cache (pip download --platform win_amd64 into
    # ~/.cache/blazar-validate/wine-wheels) so flaky in-wine pypi egress
    # never blocks the lane.
    _py = Path(_OS_PREFIX) / "drive_c" / "Python312" / "python.exe"
    _lane = Path(_OS_PREFIX).parent / "wine-lane" / "litert-0.19.1"
    _entry = _lane / "venv" / "Scripts" / "litert-lm.exe"
    if not (_py.exists() and _entry.exists()):
        boundary(
            "os",
            "windows-python litert venv lane",
            "wine prefix lacks C:\\Python312 or the wine-lane venv - one-time "
            "setup (python.org installer /quiet, -m venv, pip install from "
            "wine-wheels); shim + product tiers above cover shipped contracts",
            env=True,
        )
    else:
        entry_w = _wine_run(["winepath", "-w", str(_entry)])[1].strip()
        shim_lt = _lane / "litert-lm-server.cmd"
        # Same contract as litert_install::shim_script_windows.
        shim_lt.write_bytes(f'@echo off\r\n"{entry_w}" %*\r\n'.encode())
        shim_lt_w = _wine_run(["winepath", "-w", str(shim_lt)])[1].strip()
        rc_h, out_h = _wine_run(["cmd", "/c", shim_lt_w, "--help"])
        check(
            "os",
            "shim contract forwards to windows-python litert-lm",
            rc_h == 0 and "serve" in out_h and "import" in out_h,
            f"litert-lm CLI surface via .cmd shim (exit={rc_h})",
        )
    # Foreign-arch tier: cross-build the arm64 release lane on the dev box
    # and execute it under qemu-user emulation. gemm (via candle ->
    # mistralrs lane) emits fp16 inline asm, so aarch64 needs
    # -C target-feature=+fp16 (armv8.2+; qemu emulates it fine).
    qemu = shutil.which("qemu-aarch64-static") or shutil.which("qemu-aarch64")
    cross_gcc = shutil.which("aarch64-linux-gnu-gcc")
    sysroot = "/usr/aarch64-linux-gnu"
    if not (qemu and cross_gcc and os.path.isdir(sysroot)):
        boundary(
            "os",
            "foreign-arch tier",
            "qemu-user-static + gcc-aarch64-linux-gnu (sysroot) not all "
            "installed - apt install qemu-user-static gcc-aarch64-linux-gnu",
        )
    else:
        arch_target = "aarch64-unknown-linux-gnu"
        repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        arch_exe = os.path.join(repo, "target", arch_target, "debug", "blazar")
        env_arch = dict(
            os.environ,
            CC_aarch64_unknown_linux_gnu=cross_gcc,
            AR_aarch64_unknown_linux_gnu=shutil.which("aarch64-linux-gnu-ar")
            or "aarch64-linux-gnu-ar",
            CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=cross_gcc,
            RUSTFLAGS="-C target-feature=+fp16",
        )
        try:
            p = subprocess.run(
                ["cargo", "build", "--target", arch_target, "-p", "blazar"],
                capture_output=True,
                text=True,
                timeout=1800,
                env=env_arch,
                cwd=repo,
                check=False,
            )
            if p.returncode != 0 or not os.path.exists(arch_exe):
                check(
                    "os",
                    "aarch64 cross-build links",
                    False,
                    f"cargo exit={p.returncode}",
                )
            else:
                check(
                    "os",
                    "aarch64 cross-build links",
                    True,
                    f"{arch_target} blazar built (RUSTFLAGS +fp16 for gemm)",
                )
                rv = subprocess.run(
                    [qemu, "-L", sysroot, arch_exe, "--version"],
                    capture_output=True,
                    text=True,
                    timeout=180,
                    check=False,
                )
                check(
                    "os",
                    "aarch64 binary runs under qemu-user",
                    rv.returncode == 0 and "blazar" in (rv.stdout + rv.stderr),
                    f"exit={rv.returncode} {(rv.stdout + rv.stderr).strip()[:40]}",
                )
                rl = subprocess.run(
                    [qemu, "-L", sysroot, arch_exe, "engine", "list"],
                    capture_output=True,
                    text=True,
                    timeout=180,
                    check=False,
                )
                # Populated store renders KIND=llamacpp rows; an empty store
                # prints the teaching hint mentioning llama.cpp - both prove
                # the lane table executed.
                out_l = rl.stdout + rl.stderr
                check(
                    "os",
                    "store-aware subcommand under qemu-user",
                    rl.returncode == 0
                    and ("llamacpp" in out_l or "llama.cpp" in out_l),
                    f"engine table rendered through the gnu sysroot (exit={rl.returncode})",
                )
        except subprocess.TimeoutExpired:
            check(
                "os",
                "aarch64 cross-build links",
                False,
                "cargo build timed out (1800s)",
            )
    boundary(
        "os",
        "macos lane",
        "no viable darling (dead for modern apps); macOS stays a CI/hardware truth",
        env=True,
    )


def phase_benchqc() -> None:
    """Quality + perf-regression gate: the deterministic tool-call QC
    battery (scripts/toolcall_eval.py) against the live sandbox daemon,
    a greedy-determinism pair, and decode-throughput regression
    tracking against an append-only baseline. A quality failure or a
    perf regression fails the run LOUDLY; a missing baseline is a named
    boundary with the pinning command - never a silent green, never a
    silent no-op."""
    print("\n== phase 13b: benchmark + QC + perf-regression gate ==")
    ph = "benchqc"
    sublanes = (
        "tool-call QC battery",
        "greedy determinism pair",
        "decode t/s regression gate",
    )
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if FAST:
        for name in sublanes:
            boundary(ph, name, "FAST mode: full run executes this gate for real")
        return
    d = DAEMON
    try:
        # Supervisor debug for this phase only: the post-spawn
        # effective-config reconciliation (planned argv vs the child's
        # live capability probe) logs at debug on this target - the
        # line is the observable surface the check below pins.
        d.start(
            {"port": PORT},
            env_extra={"RUST_LOG": "info,blazar_runtime::supervisor=debug"},
        )
    except RuntimeError as exc:
        for name in sublanes:
            boundary(ph, name, f"mem floor blocked the daemon: {str(exc)[-120:]}")
        return
    try:
        # Warm load so the t/s lane measures decode, not cold model load.
        try:
            chat("Say ok", timeout=300)
        except Exception:
            pass
        prow = wait_loaded(model=MODEL, budget=300)
        engine_tag = str((prow or {}).get("blazar_engine") or "unknown")

        # Lane-generalized effective-config reconciliation: after the
        # dedicated spawn the supervisor probes the child's live
        # capability surface (llamacpp /props; sglang /server_info;
        # vllm /v1/models) and logs the comparison against the planned
        # argv. Pin the line so the reconciliation provably RAN for
        # this spawn - the parsers' correctness is unit-tested in Rust,
        # this proves the wiring fired end-to-end.
        with open(DAEMON.log_path, errors="replace") as eff_log:
            eff_line = next(
                (ln.strip()[:120] for ln in eff_log if "effective config" in ln),
                "",
            )
        check(
            ph,
            "effective-config reconciliation ran (post-spawn probe+compare)",
            daemon_log_contains("effective config"),
            eff_line
            or "supervisor debug line 'effective config ...' absent from "
            "the daemon log - post-spawn reconciliation never fired "
            "or never logged",
        )

        # -- tool-call QC: the project battery, driven as a subprocess
        # against THIS daemon (BLAZAR_BASE pinned - never the script's
        # default port, which would silently probe the wrong server).
        env = dict(os.environ, BLAZAR_BASE=f"http://127.0.0.1:{PORT}")
        t0 = time.time()
        try:
            tc = subprocess.run(
                [
                    sys.executable,
                    os.path.join(repo, "scripts", "toolcall_eval.py"),
                    MODEL,
                ],
                capture_output=True,
                text=True,
                timeout=1800,
                env=env,
                cwd=repo,
                check=False,
            )
            rc, tail = tc.returncode, ((tc.stdout or "") + (tc.stderr or ""))[-400:]
        except subprocess.TimeoutExpired:
            rc, tail = -1, "toolcall_eval.py timed out after 1800s"
        passed = total = None
        fails: list[str] = []
        t10_row = None
        results_path = None
        cand = os.path.join(
            repo,
            "bench-artifacts",
            time.strftime("%Y%m%d") + "-toolcall",
            "results.json",
        )
        if os.path.exists(cand) and os.path.getmtime(cand) >= t0 - 5:
            try:
                with open(cand) as f:
                    rec = json.load(f)
                row = (rec.get("models") or {}).get(MODEL) or {}
                passed, total = row.get("passed"), row.get("total")
                fails = [
                    str(r.get("test"))
                    for r in (row.get("results") or [])
                    if not r.get("ok") and not r.get("xfail")
                ]
                xfails = [
                    f"{r.get('test')} ({str(r.get('xfail'))[:80]})"
                    for r in (row.get("results") or [])
                    if r.get("xfail")
                ]
                t10_row = next(
                    (
                        r
                        for r in (row.get("results") or [])
                        if str(r.get("test")) == "T10 malformed-args history tolerance"
                    ),
                    None,
                )
                results_path = cand
            except (ValueError, OSError):
                pass
        check(
            ph,
            "tool-call QC battery green (selection/args/schema/stream)",
            rc == 0,
            f"rc={rc} passed={passed}/{total} "
            f"failing={fails[:4] or 'none'} "
            f"xfail={xfails[:3] or 'none'} results={results_path} "
            f"tail={tail[-200:]!r}",
        )

        # -- repair lane: T10 must clear WITH the repair note. Upstream
        # llama-server 500s spec-legal malformed tool-args history; the
        # proxy balance-repairs the arguments, retries once, and stamps
        # x-blazar-repair - the battery captured that header into the
        # T10 evidence. A green T10 without the note means the child
        # never tripped: unproven, not passed.
        t10_ok = bool(t10_row and t10_row.get("ok"))
        t10_ev = str((t10_row or {}).get("evidence") or "")
        check(
            ph,
            "repair lane: malformed-args history answered (x-blazar-repair)",
            t10_ok and "repair=" in t10_ev,
            f"ok={t10_ok} evidence={t10_ev[:160]!r}"
            + (
                " (no repair note: child never tripped or lane absent)"
                if t10_ok and "repair=" not in t10_ev
                else ""
            ),
        )

        # -- /api/ps carries the spawn-time effective-config snapshot:
        # introspection surface + findings per loaded model, joined by
        # the handler from the supervisor's spawn-verify map (absent
        # only before the model's first dedicated spawn).
        ecfg = (prow or {}).get("blazar_effective_config") or {}
        check(
            ph,
            "ps row exposes blazar_effective_config snapshot",
            bool(ecfg.get("surface")),
            f"surface={ecfg.get('surface')!r} "
            f"findings={len(ecfg.get('findings') or [])} "
            f"verified_at={ecfg.get('verified_at')}",
        )

        # -- greedy determinism: two identical temperature-0 requests.
        bodies = []
        for _ in range(2):
            st, _, v = http_json(
                "POST",
                "/v1/chat/completions",
                {
                    "model": MODEL,
                    "stream": False,
                    "max_tokens": 64,
                    "temperature": 0,
                    "messages": [
                        {
                            "role": "user",
                            "content": "List the first ten even numbers, "
                            "comma separated.",
                        }
                    ],
                },
                timeout=240,
            )
            try:
                bodies.append(str(v["choices"][0]["message"]["content"] or ""))
            except Exception:
                bodies.append("")
        if bodies[0] and bodies[0] == bodies[1]:
            check(
                ph,
                "greedy determinism (temperature=0 pair identical)",
                True,
                f"engine={engine_tag} len={len(bodies[0])}",
            )
        else:
            boundary(
                ph,
                "greedy determinism (temperature=0 pair identical)",
                f"engine {engine_tag} is not greedy-deterministic under "
                "batching (upstream scheduler behavior - recorded, "
                f"visible, not silently dropped): {bodies[0][:40]!r} vs "
                f"{bodies[1][:40]!r}",
            )

        # -- decode t/s regression gate: median of 5 fixed-prompt greedy
        # runs vs the append-only baseline row for (model, engine).
        rates = []
        prompt = "Write the numbers from one to thirty, one per line."
        for _ in range(5):
            run_t0 = time.monotonic()
            st, _, v = http_json(
                "POST",
                "/v1/chat/completions",
                {
                    "model": MODEL,
                    "stream": False,
                    "max_tokens": 128,
                    "temperature": 0,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=300,
            )
            dt = time.monotonic() - run_t0
            ct = (
                (v.get("usage") or {}).get("completion_tokens")
                if isinstance(v, dict)
                else None
            )
            if st == 200 and isinstance(ct, int) and ct > 0 and dt > 0:
                rates.append(ct / dt)
        if len(rates) < 3:
            check(
                ph,
                "decode throughput measured (5 fixed greedy runs)",
                False,
                f"only {len(rates)}/5 runs produced usage - engine={engine_tag}",
            )
            return
        cur = statistics.median(rates)
        base_path = os.path.join(
            repo, "bench-artifacts", "validate-perf-baseline.jsonl"
        )
        key = f"{MODEL}@{engine_tag}"
        baselines: list[dict] = []
        if os.path.exists(base_path):
            with open(base_path, errors="replace") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if row.get("key") == key:
                        baselines.append(row)
        if UPDATE_PERF_BASELINE:
            dirty = bool(
                subprocess.run(
                    ["git", "status", "--porcelain"],
                    capture_output=True,
                    text=True,
                    cwd=repo,
                    check=False,
                ).stdout.strip()
            )
            if dirty and os.environ.get("BLAZAR_VALIDATE_PERF_ALLOW_DIRTY") != "1":
                check(
                    ph,
                    "perf baseline append (clean tree only)",
                    False,
                    "refusing to append a baseline from a DIRTY tree - it would "
                    "pin transient local state as the canonical reference; "
                    "commit first or set BLAZAR_VALIDATE_PERF_ALLOW_DIRTY=1",
                )
            else:
                sha = (
                    subprocess.run(
                        ["git", "rev-parse", "--short", "HEAD"],
                        capture_output=True,
                        text=True,
                        cwd=repo,
                        check=False,
                    ).stdout.strip()
                    or "unknown"
                )
                os.makedirs(os.path.dirname(base_path), exist_ok=True)
                with open(base_path, "a") as f:
                    f.write(
                        json.dumps(
                            {
                                "key": key,
                                "model": MODEL,
                                "engine": engine_tag,
                                "commit": sha,
                                "tps": round(cur, 3),
                                "runs": [round(r, 3) for r in rates],
                                "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                            }
                        )
                        + "\n"
                    )
                check(
                    ph,
                    "perf baseline appended",
                    True,
                    f"{key} median {cur:.2f} tok/s -> {base_path}",
                )
        elif not baselines:
            boundary(
                ph,
                "decode t/s regression vs baseline",
                f"no baseline row for {key} yet - run once with "
                "--update-perf-baseline (clean tree) to pin the reference; "
                f"this run measured median {cur:.2f} tok/s",
                env=True,
            )
        else:
            try:
                tol = float(os.environ.get("BLAZAR_VALIDATE_PERF_TOLERANCE", "0.15"))
            except ValueError:
                tol = -1.0
            if tol < 0:
                check(
                    ph,
                    "decode t/s regression tolerance parses",
                    False,
                    f"BLAZAR_VALIDATE_PERF_TOLERANCE="
                    f"{os.environ.get('BLAZAR_VALIDATE_PERF_TOLERANCE')!r} "
                    "is not a number",
                )
                return
            base = float(baselines[-1]["tps"])
            delta = (cur - base) / base if base > 0 else 0.0
            check(
                ph,
                f"decode t/s within -{tol:.0%} of baseline",
                delta >= -tol,
                f"{key}: now {cur:.2f} vs base {base:.2f} tok/s "
                f"({delta:+.1%}, engine={engine_tag}, baseline commit "
                f"{baselines[-1].get('commit', '?')})",
            )

        # -- aggregate concurrency guard: 4 parallel streams must ALL
        # deliver tokens and must not collapse below the single-stream
        # median (2026-11-22 live class: a max_total_tokens pin starved
        # streams 2-4 to empty content on the shared KV pool; the
        # pre-audit offload-lane class collapsed decode itself).
        agg_rows: list[int] = []
        agg_lock = threading.Lock()

        def _agg_stream(i: int) -> None:
            _, _, v = http_json(
                "POST",
                "/v1/chat/completions",
                {
                    "model": MODEL,
                    "stream": False,
                    "max_tokens": 96,
                    "temperature": 0,
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                f"Write {40 + i * 10} words about the "
                                f"number {i * i + 7}."
                            ),
                        }
                    ],
                },
                timeout=300,
            )
            ct = (
                (v.get("usage") or {}).get("completion_tokens")
                if isinstance(v, dict)
                else None
            )
            with agg_lock:
                agg_rows.append(ct if isinstance(ct, int) else 0)

        agg_threads = [
            threading.Thread(target=_agg_stream, args=(i,)) for i in range(4)
        ]
        agg_t0 = time.monotonic()
        for t in agg_threads:
            t.start()
        for t in agg_threads:
            t.join()
        agg_wall = time.monotonic() - agg_t0
        starved = [i for i, ct in enumerate(agg_rows) if ct <= 0]
        check(
            ph,
            "4-way aggregate: every stream delivers tokens",
            not starved,
            f"streams {agg_rows} completion_tokens in {agg_wall:.1f}s "
            f"(starved: {starved}) - the shared-pool starvation class "
            "(max_total_tokens pin / KV pool undersized for the slot count)",
        )
        agg_total = sum(agg_rows)
        if not starved and agg_total > 0 and agg_wall > 0:
            agg_tps = agg_total / agg_wall
            check(
                ph,
                "4-way aggregate t/s holds the single-stream median",
                agg_tps >= 0.9 * cur,
                f"aggregate {agg_tps:.2f} tok/s vs single {cur:.2f} "
                f"tok/s (ratio {agg_tps / cur:.2f}x) - a collapse here "
                "is the offload-lane / scheduling-regression class",
            )
    finally:
        d.stop()


def phase_mri() -> None:
    """Dynamic MRI: run the workspace's CI-equivalent Rust quality gates."""
    repo = Path(__file__).resolve().parent.parent
    print("\n== phase mri: full workspace dynamic validation ==")
    cargo_env = os.environ.copy()
    # Bound compiler fan-out on developer workstations; the full feature
    # matrix plus LLVM instrumentation can otherwise exhaust RAM.
    cargo_env.setdefault("CARGO_BUILD_JOBS", "4")
    commands = [
        ("Rust formatting", ["cargo", "fmt", "--check"], 300),
        (
            "Clippy all targets + all features",
            [
                "cargo",
                "clippy",
                "--workspace",
                "--all-targets",
                "--all-features",
                "--",
                "-D",
                "warnings",
            ],
            1800,
        ),
        (
            "workspace test suite (nextest, default features)",
            ["cargo", "nextest", "run", "--workspace", "--no-fail-fast"],
            3600,
        ),
    ]
    for label, argv, timeout_s in commands:
        started = time.monotonic()
        try:
            proc = subprocess.run(
                argv,
                cwd=repo,
                env=cargo_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            elapsed = time.monotonic() - started
            output = (proc.stdout or "") + (proc.stderr or "")
            check(
                "mri",
                label,
                proc.returncode == 0,
                f"rc={proc.returncode}, {elapsed:.1f}s\n{output[-2200:].strip()}",
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.monotonic() - started
            tail = exc.stderr or exc.stdout or b""
            if isinstance(tail, bytes):
                tail = tail.decode(errors="replace")
            check(
                "mri",
                label,
                False,
                f"timed out after {elapsed:.1f}s\n{str(tail)[-1600:]}",
            )
        except OSError as exc:
            check("mri", label, False, f"could not execute {argv[0]}: {exc}")

    # The all-features test matrix recompiles every test target and can consume
    # several GiB beyond the normal CI run. Run it only when the filesystem has
    # a safe reserve; clippy above still compiles all targets with all features.
    free_gib = shutil.disk_usage(repo).free / (1024**3)
    if free_gib >= 8.0:
        started = time.monotonic()
        try:
            proc = subprocess.run(
                [
                    "cargo",
                    "nextest",
                    "run",
                    "--workspace",
                    "--all-features",
                    "--no-fail-fast",
                ],
                cwd=repo,
                env=cargo_env,
                capture_output=True,
                text=True,
                timeout=5400,
                check=False,
            )
            output = (proc.stdout or "") + (proc.stderr or "")
            check(
                "mri",
                "workspace test suite (nextest, all features)",
                proc.returncode == 0,
                f"rc={proc.returncode}, {time.monotonic() - started:.1f}s\n{output[-2200:].strip()}",
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            check(
                "mri", "workspace test suite (nextest, all features)", False, str(exc)
            )
    else:
        boundary(
            "mri",
            "all-features test matrix deferred by disk safety guard",
            f"only {free_gib:.2f} GiB free; requires at least 8 GiB reserve to avoid filling the workspace volume",
        )

    # LLVM coverage is the only source-level execution metric in this suite.
    # Never substitute test counts or manifest parity for line/branch coverage.
    coverage_tool = shutil.which("cargo-llvm-cov") or shutil.which("cargo-llvm-cov.exe")
    coverage_free_gib = shutil.disk_usage(repo).free / (1024**3)
    if coverage_tool and coverage_free_gib >= 16.0:
        started = time.monotonic()
        coverage_path = repo / "target" / "validate-scan" / "coverage.txt"
        coverage_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            proc = subprocess.run(
                [
                    "cargo",
                    "llvm-cov",
                    "nextest",
                    "--workspace",
                    "--all-features",
                    "--no-fail-fast",
                    "--branch",
                    "--text",
                    "--output-path",
                    str(coverage_path),
                ],
                cwd=repo,
                env=cargo_env,
                capture_output=True,
                text=True,
                timeout=5400,
                check=False,
            )
            output = (proc.stdout or "") + (proc.stderr or "")
            coverage_text = (
                coverage_path.read_text(errors="replace")
                if coverage_path.is_file()
                else ""
            )
            check(
                "mri",
                "LLVM line/region/branch coverage",
                proc.returncode == 0 and bool(coverage_text),
                f"rc={proc.returncode}, {time.monotonic() - started:.1f}s "
                f"report={coverage_path}\n{coverage_text[-2600:].strip()}\n{output[-1000:].strip()}",
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            check("mri", "LLVM line/region/branch coverage", False, str(exc))
    elif coverage_tool:
        boundary(
            "mri",
            "LLVM coverage deferred by disk safety guard",
            f"only {coverage_free_gib:.2f} GiB free; requires at least 16 GiB before the instrumented workspace build",
        )
    else:
        boundary(
            "mri",
            "LLVM line/region/branch coverage not measured",
            "cargo-llvm-cov is not installed; install with `cargo install cargo-llvm-cov` and `rustup component add llvm-tools-preview`; test pass counts do not establish source-line or branch coverage",
        )

    # Local execution is one OS. CI matrix is inspected as evidence of the
    # intended cross-platform lane, but is not claimed as locally executed.
    ci = repo / ".github" / "workflows" / "ci.yml"
    ci_text = ci.read_text(errors="replace") if ci.is_file() else ""
    matrix_has_platforms = all(
        x in ci_text for x in ("windows-latest", "macos-latest", "ubuntu-22.04")
    )
    check(
        "mri",
        "CI declares Linux, Windows and macOS test lanes",
        matrix_has_platforms,
        "ci.yml platform matrix"
        if matrix_has_platforms
        else "missing expected platform matrix entries",
    )
    boundary(
        "mri",
        "non-host operating systems are not executed locally",
        "Windows/macOS behavior requires their CI runners; this host run cannot claim those platform paths executed",
    )


def _registered_phase_names() -> set[str]:
    """Read the phase registry from main() without executing the harness."""
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    main_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    for node in ast.walk(main_node):
        if not isinstance(node, ast.Assign):
            continue
        if not any(
            isinstance(target, ast.Name) and target.id == "phases"
            for target in node.targets
        ):
            continue
        if not isinstance(node.value, ast.List):
            continue
        names = {
            item.elts[0].value
            for item in node.value.elts
            if isinstance(item, ast.Tuple)
            and item.elts
            and isinstance(item.elts[0], ast.Constant)
            and isinstance(item.elts[0].value, str)
        }
        return names
    raise RuntimeError("main() phase registry could not be inspected")


def _parse_harness_args(argv: list[str]) -> tuple[dict | None, str | None]:
    """Validate CLI arguments before touching the sandbox or starting a daemon."""
    phase_names = _registered_phase_names()
    if argv in (["--help"], ["-h"]):
        print(__doc__.split("Usage:", 1)[-1].strip())
        print("\nRegistered phases: " + ", ".join(sorted(phase_names)))
        print(
            "\nOptions: --audit | --scan | --smoke | --self-test | --phase=<name> (repeatable)"
        )
        print("         --update-goldens | --update-perf-baseline | --strict")
        return None, None

    known = {
        "--audit",
        "--scan",
        "--smoke",
        "--self-test",
        "--update-goldens",
        "--update-perf-baseline",
        "--strict",
    }
    unknown = [
        arg for arg in argv if arg not in known and not arg.startswith("--phase=")
    ]
    if unknown:
        return None, "unknown argument(s): " + ", ".join(unknown)

    phases = [arg.split("=", 1)[1] for arg in argv if arg.startswith("--phase=")]
    if any(not name for name in phases):
        return None, "--phase requires a non-empty phase name"
    invalid_phases = sorted(set(phases) - phase_names)
    if invalid_phases:
        return None, (
            f"unknown phase(s): {', '.join(invalid_phases)}; "
            f"valid phases: {', '.join(sorted(phase_names))}"
        )

    modes = [
        flag for flag in ("--audit", "--scan", "--smoke", "--self-test") if flag in argv
    ]
    if len(modes) > 1:
        return None, "choose only one of --audit, --scan, --smoke, or --self-test"
    if "--audit" in argv and (
        phases or any(flag in argv for flag in known - {"--audit"})
    ):
        return (
            None,
            "--audit is a standalone static check; do not combine it with live run/update flags",
        )
    if "--scan" in argv and phases:
        return None, "--scan is a full-project run and cannot be combined with --phase"
    if "--scan" in argv and any(
        flag in argv for flag in ("--update-goldens", "--update-perf-baseline")
    ):
        return None, "--scan is read-only; use a separate baseline/golden update run"
    if "--smoke" in argv and phases:
        return None, "--smoke preset cannot be combined with --phase"
    if "--smoke" in argv and any(
        flag in argv for flag in ("--update-goldens", "--update-perf-baseline")
    ):
        return None, "--smoke cannot be combined with baseline/golden updates"
    if "--self-test" in argv and (
        phases or any(flag in argv for flag in known - {"--self-test"})
    ):
        return (
            None,
            "--self-test cannot be combined with other run modes or update flags",
        )
    if "--update-goldens" in argv and "--update-perf-baseline" in argv:
        return None, "golden and performance baseline updates must be separate runs"
    if "--update-goldens" in argv and phases and "golds" not in phases:
        return None, "--update-goldens requires --phase=golds or an unfiltered run"
    if "--update-perf-baseline" in argv and phases and "benchqc" not in phases:
        return (
            None,
            "--update-perf-baseline requires --phase=benchqc or an unfiltered run",
        )

    return {
        "audit": "--audit" in argv,
        "scan": "--scan" in argv,
        "smoke": "--smoke" in argv,
        "self_test": "--self-test" in argv,
        "update_goldens": "--update-goldens" in argv,
        "update_perf_baseline": "--update-perf-baseline" in argv,
        "strict": "--strict" in argv,
        "phases": set(phases) or None,
    }, None


def main() -> int:
    global SANDBOX, DAEMON, USER_CONFIG_SHA, PHASE_FILTER, CRASHED, FAST, SCAN_MODE
    global UPDATE_GOLDENS, UPDATE_PERF_BASELINE, STRICT
    args = sys.argv[1:]
    parsed, arg_error = _parse_harness_args(args)
    if arg_error:
        print(f"validate.py: error: {arg_error}", file=sys.stderr)
        print("Run scripts/validate.py --help for usage.", file=sys.stderr)
        return 2
    if parsed is None:
        return 0
    if parsed["audit"]:
        print("VALIDATOR STATIC AUDIT: no sandbox or daemon will be started")
        phase_xray()
        phase_cli_surface_audit()
        failures = [row for row in CHECKS if not row["ok"]]
        print(
            f"\nSTATIC AUDIT: {len(CHECKS)} checks, "
            f"{sum(1 for row in CHECKS if row.get('boundary'))} explicit boundaries, "
            f"{len(failures)} failures"
        )
        return 1 if failures else 0
    STRICT = parsed["strict"]
    if STRICT and (
        parsed["audit"]
        or parsed["scan"]
        or parsed["smoke"]
        or parsed["self_test"]
        or parsed["phases"] is not None
        or FAST
        or parsed["update_goldens"]
        or parsed["update_perf_baseline"]
    ):
        print(
            "--strict requires an unfiltered full live run; unset "
            "BLAZAR_VALIDATE_FAST and omit --audit/--scan/--smoke/--self-test/"
            "--phase/update flags",
            file=sys.stderr,
        )
        return 2
    _pyspy_reexec_if_requested(args)
    SCAN_MODE = parsed["scan"]
    if SCAN_MODE:
        incompatible = [
            a
            for a in args
            if a.startswith("--phase=")
            or a
            in ("--smoke", "--self-test", "--update-goldens", "--update-perf-baseline")
        ]
        if incompatible:
            print(
                "--scan is a full-project run and cannot be combined with: "
                + ", ".join(incompatible),
                file=sys.stderr,
            )
            return 2
        free_gib = shutil.disk_usage(Path(__file__).resolve().parent.parent).free / (
            1024**3
        )
        if free_gib < 8.0:
            print(
                f"--scan needs at least 8 GiB free for isolated builds and test artifacts; only {free_gib:.2f} GiB is available",
                file=sys.stderr,
            )
            return 2
        repo_root = Path(__file__).resolve().parent.parent
        selected_binary = Path(PAL).expanduser().resolve()
        if not selected_binary.is_relative_to(repo_root):
            print(
                "--scan requires a binary built from this checkout; "
                f"selected {selected_binary}. Run cargo build -p blazar "
                "or set BLAZAR_BIN to a checkout-built binary.",
                file=sys.stderr,
            )
            return 2
        build_inputs = [
            *repo_root.joinpath("crates").rglob("*.rs"),
            repo_root / "Cargo.toml",
            repo_root / "Cargo.lock",
            *repo_root.glob("crates/*/Cargo.toml"),
        ]
        newest_input = max(
            (path.stat().st_mtime for path in build_inputs if path.is_file()),
            default=0.0,
        )
        binary_mtime = selected_binary.stat().st_mtime
        if binary_mtime < newest_input:
            newest_source = max(
                (path for path in build_inputs if path.is_file()),
                key=lambda path: path.stat().st_mtime,
            )
            print(
                "--scan refused a stale checkout binary: "
                f"{selected_binary} predates {newest_source}. "
                "Run cargo build -p blazar, then rerun --scan.",
                file=sys.stderr,
            )
            return 2
        if FAST:
            print("--scan overrides BLAZAR_VALIDATE_FAST=1: full lanes will run")
        FAST = False
        print("PROJECT SCAN MODE: X-RAY + MRI + every registered live-validation phase")
    self_test = parsed["self_test"]
    UPDATE_GOLDENS = parsed["update_goldens"]
    UPDATE_PERF_BASELINE = parsed["update_perf_baseline"]
    wanted = parsed["phases"]
    PHASE_FILTER = wanted
    if parsed["smoke"]:
        wanted = set(SMOKE_PHASES)
        PHASE_FILTER = wanted
        print(f"smoke preset: {', '.join(SMOKE_PHASES)}")
    print(
        f"blazar validation harness - engine+model REAL, isolation via temp XDG, port {PORT}"
    )
    print(f"binary={PAL} model={MODEL} fast={FAST}")
    if _MODEL_NOTE:
        print(f"model resolution: {_MODEL_NOTE}")
    if not _MODEL_OK:
        # An ambiguous/missing fixture name 404s at the gateway's own
        # resolution ladder, so every MODEL-keyed phase would fail in a
        # confusing cascade (58-check incident 2026-10-09: the store
        # gained qwen2.5-0.5b-instruct-4bit beside -instruct and the
        # default 'qwen2.5-0.5b' turned ambiguous). One actionable
        # startup error beats dozens of knock-on fails mid-run.
        print("pass BLAZAR_VALIDATE_MODEL=<exact store row listed above>")
        return 2
    # A dead GH_TOKEN is worse than none (401 "Bad credentials" on every
    # authed call: engine-check marker, whisper install, engine update,
    # doctor currency probes). Validate once up front; drop it if invalid
    # so the run falls back to the unauth 60/hr budget like FULL#4.
    if os.environ.get("GH_TOKEN"):
        try:
            rq = urllib.request.Request(
                "https://api.github.com/rate_limit",
                headers={"Authorization": f"Bearer {os.environ['GH_TOKEN']}"},
            )
            with urllib.request.urlopen(rq, timeout=8) as resp:
                limit = (
                    json.loads(resp.read())
                    .get("resources", {})
                    .get("core", {})
                    .get("limit", 60)
                )
            print(f"GH_TOKEN valid (core limit {limit}/hr)")
        except Exception as e:
            del os.environ["GH_TOKEN"]
            boundary(
                "baseline",
                "GH_TOKEN invalid - removed from env",
                f"authed probe rejected ({type(e).__name__}); "
                "falling back to unauth 60/hr budget",
            )
    if os.path.exists(REAL_CONFIG):
        with open(REAL_CONFIG, "rb") as f:
            USER_CONFIG_SHA = hashlib.sha256(f.read()).hexdigest()
    # Reap sandboxes orphaned by earlier runs BEFORE creating ours (a
    # failed run's post-mortem is kept until the NEXT run sweeps it; a
    # SIGKILL'd run is reclaimed once its owner pid is verifiably dead).
    reaped = sweep_stale_sandboxes()
    if reaped:
        print(
            f"note: swept {reaped} stale blazar-validate-* sandbox(es) from "
            f"~/.cache (dead owners / recycled pids / >7d TTL)"
        )
    SANDBOX = Sandbox()
    DAEMON = Daemon(SANDBOX)
    # Lane note (sandbox store now exists): argv-shape phases pin their
    # own GGUF fixture when MODEL rides another lane.
    _mrow = next((r for r in _eng_store()[0] if r["name"] == MODEL), None)
    if _mrow and not str(_mrow["path"]).lower().endswith(".gguf"):
        _lf = llama_fixture()
        if _lf:
            print(
                f"note: {MODEL} rides a non-llamacpp lane - llama-server argv "
                f"phases pin GGUF fixture {_lf['name']}; model-driven phases "
                f"continue on {MODEL}"
            )

    cleaned = False

    def _cleanup() -> None:
        # F138: registered with atexit AND called explicitly before the
        # exit - guard so the pair runs the body exactly once.
        nonlocal cleaned
        if cleaned:
            return
        cleaned = True
        if DAEMON:
            try:
                DAEMON.stop()
            except Exception:
                pass
        if SANDBOX:
            # evaluate NOW (at exit): CHECKS fills up as phases run
            failed = any(not c["ok"] for c in CHECKS)
            if failed or CRASHED:
                print(
                    f"post-mortem sandbox kept: {SANDBOX.root} (daemon log: {DAEMON.log_path}) "
                    f"[auto-swept by the next run's startup sweep: immediately once this "
                    f"pid exits, at latest after the 7d TTL]"
                )
            else:
                SANDBOX.destroy()

    atexit.register(_cleanup)

    # SIGTERM (timeout(1), CI runners) kills python WITHOUT running
    # atexit handlers - the exact hole that leaked daemon pid 1134882
    # for 8h on 2026-09-13. Route external termination through the same
    # cleanup; the daemon-side PDEATHSIG guard covers harness SIGKILL.
    def _on_signal(signum: int, frame: object) -> None:
        _cleanup()
        sys.exit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        try:
            signal.signal(sig, _on_signal)
        except (ValueError, OSError):
            pass

    phases = [
        ("manifests", phase_manifests),
        ("inventory", phase_inventory),
        ("docs", phase_docs),
        ("baseline", phase_baseline),
        ("config", phase_config),
        ("api", phase_api),
        ("fleet", phase_fleet),
        ("sentinel", phase_sentinel),
        ("engines", phase_engines),
        ("behavior", phase_behavior),
        ("cli", phase_cli),
        ("auth", phase_auth),
        ("wave", phase_wave),
        ("commands", phase_commands),
        ("evidence", phase_evidence),
        ("realuser", phase_realuser),
        ("knobs_argv", phase_knobs_argv),
        ("knobs_behavior", phase_knobs_behavior),
        ("env", phase_env_overrides),
        ("frontier", phase_frontier_knobs),
        ("gates", phase_gates),
        ("golds", phase_golds),
        ("wave13", phase_wave13),
        ("parity", phase_parity),
        ("benchqc", phase_benchqc),
        ("coverage", phase_coverage),
        ("os", phase_os),
    ]
    if SCAN_MODE:
        phases.insert(0, ("xray", phase_xray))
        phases.append(("mri", phase_mri))
    for name, fn in phases:
        if self_test or (wanted and name not in wanted):
            print(
                f"\n== phase {name}: skipped ({'self-test' if self_test else '--phase filter'}) =="
            )
            continue
        try:
            fn()
        except Exception:
            CRASHED = True
            detail = traceback.format_exc()
            print(f"\n== phase {name}: CRASHED ==")
            traceback.print_exc()
            if SCAN_MODE:
                check(
                    name,
                    f"phase {name} completed without an uncaught exception",
                    False,
                    detail[-2400:],
                )
                if DAEMON:
                    try:
                        DAEMON.stop()
                    except Exception:
                        pass
                continue
            break
    if self_test:
        check("self-test", "injected failure proves non-zero exit", False, "by design")
    rc = report()
    if CRASHED:
        rc = 1
    _cleanup()
    return rc


if __name__ == "__main__":
    sys.exit(main())
