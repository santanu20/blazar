#!/usr/bin/env python3
"""Adaptive inference A/B harness for the v2 runtime.

Runs one served model over a fixed task set in all three adaptive modes
(off / auto / deep), on a concurrency ladder, and reports quality,
latency, token and call-count deltas alongside the raw receipts.

Design notes:
- Every request is a streaming chat completion; TTFT is the time to the
  first SSE data line, total is the time to [DONE]. The off mode pins
  X-Blazar-Adaptive: off explicitly and uses the plain legacy stream, the
  adaptive modes stream whatever the gateway's
  plan produces (legacy stream for direct-only plans, buffered-then-SSE
  once an adaptive stage ran), so the three modes are comparable on the
  same wire format.
- Mode order per (case, run) is seeded and shuffled so engine warm-up
  state does not systematically favor one mode.
- Rows are never dropped: failures and errors are kept in the JSONL and
  counted in the summary.
- Quality gate: a served engine is not deterministic per request, so the
  gate compares the modes on matched (concurrency, case, run) pairs pooled
  over the whole ladder. An adaptive mode fails a checker task only when it
  loses significantly more pairs than it wins against off (exact one-sided
  sign test), and no adaptive mode may deliver more non-answers than off.
  The stricter per-level point estimates stay in the report as information,
  and transport or gateway errors are accounted separately as reliability.
  The harness exits non-zero when the quality gate fails.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HARNESS_VERSION = "4"
ADAPTIVE_HEADER = "X-Blazar-Adaptive"
# Recovered streams carry their receipt as an SSE comment line.
RECEIPT_COMMENT = "x-blazar-adaptive-result"
MODES = ("off", "auto", "deep")
DEFAULT_CONCURRENCY = "1,2,4,8"
REQUEST_TIMEOUT_SECS = 150.0
# A paired loss counts against an adaptive mode only at this confidence.
SIGNIFICANCE = 0.05

ARITHMETIC_CASES = [
    ("arith_89x3", "Calculate 89 * 3. Reply with the result number only.", 267.0),
    ("arith_37x3", "Compute 37 * 3. Reply with the result number only.", 111.0),
    ("arith_12x12", "Evaluate 12 * 12. Reply with the result number only.", 144.0),
]
TABLE_CASE = (
    "table_pine",
    "The inventory list: pine=19, oak=7, maple=3. "
    "What is the value of pine? Reply with the label and the value.",
    ("pine", "19"),
)
SCHEMA_CASE = (
    "schema_city",
    "Name one city in France. Answer strictly as JSON with a single key "
    '"city" holding the city name.',
)
UNIT_CASE = (
    "unit_seconds_to_minutes",
    "What is 60 * 60 seconds in minutes? Reply with the number of minutes only.",
    60.0,
)
FREEFORM_CASE = (
    "freeform_sky",
    "In one sentence, explain why the sky is blue.",
)
DECOMPOSE_NEEDLE = "ZEPHYR-77"
DECOMPOSE_FILLER = (
    "Quarterly reconciliation notes: departments restate their usage "
    "thresholds, auditors reconcile the counters, and the operator signs "
    "the ledger. "
)


def build_cases() -> list[dict]:
    """Return the checker task set (deterministic prompts and answers)."""
    cases: list[dict] = []
    for name, prompt, expected in ARITHMETIC_CASES:
        cases.append(
            {"name": name, "prompt": prompt, "checker": "number", "expected": expected}
        )
    name, prompt, tokens = TABLE_CASE
    cases.append(
        {"name": name, "prompt": prompt, "checker": "tokens", "expected": tokens}
    )
    name, prompt = SCHEMA_CASE
    cases.append({"name": name, "prompt": prompt, "checker": "schema"})
    name, prompt, expected = UNIT_CASE
    cases.append(
        {"name": name, "prompt": prompt, "checker": "number", "expected": expected}
    )
    name, prompt = FREEFORM_CASE
    cases.append({"name": name, "prompt": prompt, "checker": "none"})
    return cases


def number_from_answer(answer: str) -> float | None:
    """Extract the last numeric token of an answer, or None."""
    tokens = answer.replace(",", " ").split()
    for token in reversed(tokens):
        cleaned = token.strip(".%$`*_#")
        try:
            return float(cleaned)
        except ValueError:
            continue
    return None


def check_answer(case: dict, answer: str) -> bool | None:
    """Deterministic checker; None means the task is unverifiable."""
    kind = case["checker"]
    if kind == "none":
        return None
    if kind == "number":
        value = number_from_answer(answer)
        return value is not None and abs(value - case["expected"]) < 1e-9
    if kind == "tokens":
        lowered = answer.lower()
        return all(str(token).lower() in lowered for token in case["expected"])
    if kind == "schema":
        try:
            parsed = json.loads(answer)
        except (json.JSONDecodeError, ValueError):
            return False
        city = parsed.get("city") if isinstance(parsed, dict) else None
        return isinstance(city, str) and bool(city.strip())
    raise ValueError(f"unknown checker: {kind}")


def build_decompose_case() -> dict:
    """A needle task whose prompt overflows a small context window."""
    filler = DECOMPOSE_FILLER * 900
    prompt = (
        f"{filler}\n\nThe secret codeword for this audit cycle is "
        f"{DECOMPOSE_NEEDLE}. State it in your summary.\n\n"
        "What is the secret codeword? Reply with the codeword only."
    )
    return {
        "name": "decompose_needle",
        "prompt": prompt,
        "checker": "tokens",
        "expected": (DECOMPOSE_NEEDLE, "-77"),
    }


def request_body(model: str, case: dict) -> dict:
    """Build the streaming chat request for one task."""
    body: dict = {
        "model": model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.2,
        "messages": [{"role": "user", "content": case["prompt"]}],
    }
    if case["checker"] == "schema":
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "city",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": False,
                },
            },
        }
    return body


def parse_calls(receipt: str | None) -> int | None:
    """Pull the call count out of an adaptive receipt, if present."""
    if not receipt:
        return None
    for field in receipt.split():
        if field.startswith("calls="):
            try:
                return int(field.removeprefix("calls="))
            except ValueError:
                return None
    return None


def run_one(base_url: str, model: str, case: dict, mode: str, run: int) -> dict:
    """One streaming request; returns a result row."""
    body = request_body(model, case)
    headers = {"Content-Type": "application/json"}
    # Every mode pins the header explicitly: the server default arms auto on
    # local lanes, so an unpinned "off" run would silently measure auto.
    headers[ADAPTIVE_HEADER] = mode
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers=headers,
        method="POST",
    )
    row: dict = {
        "case": case["name"],
        "mode": mode,
        "run": run,
        "ttft_ms": None,
        "total_ms": None,
        "status": None,
        "calls": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "receipt": None,
        "ok": None,
        "content": "",
        "error": None,
    }
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECS) as response:
            row["status"] = response.status
            row["receipt"] = response.headers.get("x-blazar-adaptive-result")
            parts: list[str] = []
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                # A repaired stream reports its receipt as an SSE comment
                # after [DONE]: the header was already sent when the tail
                # was still unknown. Take it as the fallback receipt.
                if line.startswith(":") and RECEIPT_COMMENT in line:
                    if row["receipt"] is None:
                        row["receipt"] = line.split(RECEIPT_COMMENT, 1)[1].strip()
                    continue
                if not line.startswith("data:"):
                    continue
                if row["ttft_ms"] is None:
                    row["ttft_ms"] = round((time.monotonic() - started) * 1000.0, 1)
                payload = line.removeprefix("data:").strip()
                if payload == "[DONE]":
                    # Keep reading: the receipt comment follows the DONE
                    # marker on a recovered stream.
                    continue
                try:
                    chunk = json.loads(payload)
                except (json.JSONDecodeError, ValueError):
                    continue
                choices = chunk.get("choices") or []
                if choices:
                    delta = (choices[0].get("delta") or {}).get("content")
                    if delta:
                        parts.append(delta)
                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    row["prompt_tokens"] = usage.get("prompt_tokens")
                    row["completion_tokens"] = usage.get("completion_tokens")
            row["total_ms"] = round((time.monotonic() - started) * 1000.0, 1)
            row["content"] = "".join(parts)
            row["ok"] = check_answer(case, row["content"])
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        row["status"] = exc.code
        row["total_ms"] = round((time.monotonic() - started) * 1000.0, 1)
        row["error"] = f"HTTP {exc.code}: {detail}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        row["total_ms"] = round((time.monotonic() - started) * 1000.0, 1)
        row["error"] = f"transport: {exc}"
    row["calls"] = parse_calls(row["receipt"])
    row["content"] = row["content"][:160]
    return row


def percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile of a non-empty list, in milliseconds."""
    ordered = sorted(values)
    rank = max(1, min(len(ordered), round(fraction * len(ordered))))
    return round(ordered[rank - 1], 1)


def summarise(rows: list[dict]) -> dict:
    """Aggregate one (mode, case, concurrency) bucket."""
    measured = [r for r in rows if r["error"] is None]
    errors = len(rows) - len(measured)
    checked = [r for r in measured if r["ok"] is not None]
    ttfts = [float(r["ttft_ms"]) for r in measured if r["ttft_ms"] is not None]
    totals = [float(r["total_ms"]) for r in measured]
    calls = [r["calls"] for r in measured if r["calls"] is not None]
    prompt_tokens = [r["prompt_tokens"] for r in measured if r["prompt_tokens"]]
    completion_tokens = [
        r["completion_tokens"] for r in measured if r["completion_tokens"]
    ]
    summary: dict = {
        "runs": len(rows),
        "errors": errors,
        "accuracy": None,
        "ttft_p50_ms": None,
        "ttft_p95_ms": None,
        "ttft_p99_ms": None,
        "latency_p50_ms": None,
        "latency_p95_ms": None,
        "calls_mean": None,
        "prompt_tokens_mean": None,
        "completion_tokens_mean": None,
    }
    if checked:
        summary["accuracy"] = round(
            sum(1 for r in checked if r["ok"]) / len(checked), 3
        )
    if ttfts:
        summary["ttft_p50_ms"] = percentile(ttfts, 0.50)
        summary["ttft_p95_ms"] = percentile(ttfts, 0.95)
        summary["ttft_p99_ms"] = percentile(ttfts, 0.99)
    if totals:
        summary["latency_p50_ms"] = percentile(totals, 0.50)
        summary["latency_p95_ms"] = percentile(totals, 0.95)
    if calls:
        summary["calls_mean"] = round(statistics.fmean(calls), 2)
    if prompt_tokens:
        summary["prompt_tokens_mean"] = round(
            statistics.fmean([float(v) for v in prompt_tokens]), 1
        )
    if completion_tokens:
        summary["completion_tokens_mean"] = round(
            statistics.fmean([float(v) for v in completion_tokens]), 1
        )
    return summary


def server_version(base_url: str) -> str:
    """Best-effort server version for the reproducibility receipt."""
    for path in ("/health", "/api/about"):
        try:
            with urllib.request.urlopen(f"{base_url}{path}", timeout=10.0) as response:
                try:
                    payload = json.loads(response.read().decode("utf-8"))
                except (json.JSONDecodeError, ValueError):
                    continue
                for key in ("version", "blazar_version", "build"):
                    if key in payload:
                        return str(payload[key])
        except (urllib.error.URLError, OSError):
            continue
    return "unknown"


def run_matrix(
    base_url: str,
    model: str,
    cases: list[dict],
    runs: int,
    concurrency: int,
    rng: random.Random,
) -> tuple[list[dict], float]:
    """Run the seeded mode-interleaved matrix at one concurrency level."""
    jobs: list[tuple[dict, str, int]] = []
    for case in cases:
        for run in range(runs):
            modes = list(MODES)
            rng.shuffle(modes)
            for mode in modes:
                jobs.append((case, mode, run))
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(lambda job: run_one(base_url, model, *job), jobs))
    for row in rows:
        row["concurrency"] = concurrency
    wall = time.monotonic() - started
    return rows, wall


def sign_test_p(losses: int, wins: int) -> float:
    """Exact one-sided sign-test p-value of seeing `losses` or more losses.

    Under the null hypothesis each discordant pair falls either way with
    probability one half, so the loss count is Binomial(losses + wins, 1/2).
    """
    discordant = losses + wins
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(losses, discordant + 1))
    return tail / (2**discordant)


def row_passed(row: dict) -> bool | None:
    """True for a correct answer, False for a wrong or empty one, None when
    the row cannot judge quality (transport error or no checker)."""
    if row["error"] is not None or row["ok"] is None:
        return None
    return bool(row["ok"])


def pooled_quality(rows: list[dict]) -> dict[tuple[str, str], dict]:
    """Per (mode, case) totals pooled over every concurrency level.

    Accuracy is judged only where a checker ran; the non-answer count covers
    every answered row, checked or not.
    """
    pooled: dict[tuple[str, str], dict] = {}
    for row in rows:
        bucket = pooled.setdefault(
            (row["mode"], row["case"]),
            {
                "answered": 0,
                "judged": 0,
                "correct": 0,
                "empty": 0,
                "accuracy": None,
                "ramble_rate": None,
            },
        )
        if row["error"] is not None:
            continue
        bucket["answered"] += 1
        bucket["empty"] += 1 if not row["content"].strip() else 0
        if row["ok"] is None:
            continue
        bucket["judged"] += 1
        bucket["correct"] += 1 if row["ok"] else 0
    for bucket in pooled.values():
        if bucket["judged"]:
            bucket["accuracy"] = round(bucket["correct"] / bucket["judged"], 3)
        if bucket["answered"]:
            bucket["ramble_rate"] = round(bucket["empty"] / bucket["answered"], 3)
    return pooled


def paired_gate(rows: list[dict]) -> tuple[bool, list[str], dict]:
    """No adaptive mode may lose significantly more matched pairs than it wins.

    Pairs are matched on (concurrency, case, run); a pair counts only when
    both rows answered, so transport errors never masquerade as quality
    failures. Cases without a checker (ok is None) are not judged here.
    """
    by_pair: dict[tuple[int, str, int], dict[str, dict]] = {}
    for row in rows:
        pair = (row["concurrency"], row["case"], row["run"])
        by_pair.setdefault(pair, {})[row["mode"]] = row
    detail: dict[str, dict] = {}
    failures: list[str] = []
    for case in sorted({row["case"] for row in rows}):
        for mode in MODES[1:]:
            losses = wins = 0
            for (_, pair_case, _), modes in by_pair.items():
                if pair_case != case or "off" not in modes or mode not in modes:
                    continue
                off_pass = row_passed(modes["off"])
                mode_pass = row_passed(modes[mode])
                if off_pass is None or mode_pass is None:
                    continue
                if off_pass and not mode_pass:
                    losses += 1
                elif mode_pass and not off_pass:
                    wins += 1
            net = wins - losses
            p_value = sign_test_p(losses, wins)
            detail[f"{case}|{mode}"] = {
                "losses": losses,
                "wins": wins,
                "net": net,
                "p_value": round(p_value, 4),
            }
            if net < 0 and p_value < SIGNIFICANCE:
                failures.append(
                    f"{case}: {mode} lost {losses} matched pairs and won {wins} "
                    f"against off (exact sign test p={p_value:.4f} < {SIGNIFICANCE})"
                )
    return not failures, failures, detail


def point_estimate_gate(pooled: dict[tuple[str, str], dict]) -> tuple[bool, list[str]]:
    """The strict reading: pooled per-case accuracy may never drop below off."""
    failures: list[str] = []
    for (mode, case), bucket in sorted(pooled.items()):
        if mode == "off" or bucket["accuracy"] is None:
            continue
        baseline = pooled.get(("off", case), {}).get("accuracy")
        if baseline is None:
            continue
        if bucket["accuracy"] < baseline:
            failures.append(
                f"{case}: {mode} pooled accuracy {bucket['accuracy']} below off {baseline}"
            )
    return not failures, failures


def ramble_gate(pooled: dict[tuple[str, str], dict]) -> tuple[bool, list[str]]:
    """No adaptive mode may deliver more non-answers than off, pooled."""
    failures: list[str] = []
    for (mode, case), bucket in sorted(pooled.items()):
        if mode == "off":
            continue
        baseline = pooled.get(("off", case), {}).get("empty")
        if baseline is None:
            continue
        if bucket["empty"] > baseline:
            failures.append(
                f"{case}: {mode} delivered {bucket['empty']} non-answers, off {baseline}"
            )
    return not failures, failures


def reliability_summary(rows: list[dict]) -> dict:
    """Transport and gateway errors, accounted apart from answer quality."""
    summary: dict[str, dict] = {}
    for mode in MODES:
        mode_rows = [row for row in rows if row["mode"] == mode]
        errors = sum(1 for row in mode_rows if row["error"] is not None)
        summary[mode] = {
            "requests": len(mode_rows),
            "errors": errors,
            "error_rate": round(errors / len(mode_rows), 3) if mode_rows else None,
            "statuses": sorted(
                {str(row["status"]) for row in mode_rows if row["error"] is not None}
            ),
        }
    summary["off"]["verdict"] = "baseline"
    off_errors = summary["off"]["errors"]
    for mode in MODES[1:]:
        summary[mode]["verdict"] = (
            "ok" if summary[mode]["errors"] <= off_errors else "more errors than off"
        )
    return summary


def quality_gate(rows: list[dict]) -> tuple[bool, list[str], dict]:
    """Quality = paired verdict and ramble invariant, both pooled."""
    pooled = pooled_quality(rows)
    paired_ok, paired_failures, paired_detail = paired_gate(rows)
    ramble_ok, ramble_failures = ramble_gate(pooled)
    point_ok, point_failures = point_estimate_gate(pooled)
    ok = paired_ok and ramble_ok
    failures = paired_failures + ramble_failures
    detail = {
        "pooled": {
            f"{mode}|{case}": bucket for (mode, case), bucket in sorted(pooled.items())
        },
        "paired": paired_detail,
        "point_estimate_ok": point_ok,
        "point_estimate_failures": point_failures,
        "ramble_rate_ok": ramble_ok,
    }
    return ok, failures, detail


def write_outputs(
    out_dir: Path,
    receipt: dict,
    rows: list[dict],
    summaries: dict,
    walls: dict[int, float],
    gate_ok: bool,
    gate_failures: list[str],
    gate_detail: dict,
    reliability: dict,
) -> None:
    """Write JSON, JSONL, CSV and Markdown artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "receipt": receipt,
        "summaries": {
            f"c{concurrency}|{mode}|{case}": summary
            for (mode, case, concurrency), summary in sorted(
                summaries.items(), key=lambda item: (item[0][2], item[0])
            )
        },
        "wall_secs_by_concurrency": {
            str(level): round(wall, 2) for level, wall in walls.items()
        },
        "quality_gate": {
            "ok": gate_ok,
            "failures": gate_failures,
            "paired": gate_detail["paired"],
            "ramble_rate_ok": gate_detail["ramble_rate_ok"],
            "point_estimate_ok": gate_detail["point_estimate_ok"],
            "point_estimate_failures": gate_detail["point_estimate_failures"],
            "pooled": gate_detail["pooled"],
        },
        "reliability": reliability,
    }
    (out_dir / "adaptive-report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    with (out_dir / "rows.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    with (out_dir / "summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "concurrency",
                "mode",
                "case",
                "runs",
                "errors",
                "accuracy",
                "ttft_p50_ms",
                "ttft_p95_ms",
                "ttft_p99_ms",
                "latency_p50_ms",
                "latency_p95_ms",
                "calls_mean",
                "prompt_tokens_mean",
                "completion_tokens_mean",
            ]
        )
        for (mode, case, concurrency), summary in sorted(
            summaries.items(), key=lambda item: (item[0][2], item[0])
        ):
            writer.writerow(
                [concurrency, mode, case]
                + [
                    summary.get(key)
                    for key in (
                        "runs",
                        "errors",
                        "accuracy",
                        "ttft_p50_ms",
                        "ttft_p95_ms",
                        "ttft_p99_ms",
                        "latency_p50_ms",
                        "latency_p95_ms",
                        "calls_mean",
                        "prompt_tokens_mean",
                        "completion_tokens_mean",
                    )
                ]
            )
    lines = [
        "# Adaptive inference A/B run",
        "",
        "## Reproducibility receipt",
        "",
    ]
    for key, value in receipt.items():
        lines.append(f"- **{key}**: {value}")
    lines.append("")
    for level in sorted(walls):
        lines.append(f"## Concurrency {level} (wall {walls[level]:.1f}s)")
        lines.append("")
        lines.append(
            "| mode | case | accuracy | TTFT p50/p95/p99 ms "
            "| latency p50/p95 ms | calls |"
        )
        lines.append("|---|---|---|---|---|---|")
        for (mode, case, concurrency), summary in sorted(
            summaries.items(), key=lambda item: (item[0][2], item[0])
        ):
            if concurrency != level:
                continue
            accuracy = summary.get("accuracy")
            accuracy_text = "n/a" if accuracy is None else f"{accuracy:.3f}"
            ttft = (
                f"{summary['ttft_p50_ms']}/{summary['ttft_p95_ms']}/"
                f"{summary['ttft_p99_ms']}"
            )
            latency = f"{summary['latency_p50_ms']}/{summary['latency_p95_ms']}"
            calls = summary.get("calls_mean")
            calls_text = "n/a" if calls is None else f"{calls:.2f}"
            lines.append(
                f"| {mode} | {case} | {accuracy_text} | {ttft} | "
                f"{latency} | {calls_text} |"
            )
        lines.append("")
    lines.append("## Pooled quality (every concurrency level)")
    lines.append("")
    lines.append(
        "| case | off acc | auto acc | deep acc | auto pairs (W-L, p) "
        "| deep pairs (W-L, p) | non-answers off/auto/deep |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    pooled = gate_detail["pooled"]
    paired = gate_detail["paired"]
    for case in sorted({key.split("|", 1)[1] for key in pooled}):
        cells: list[str] = [case]
        for mode in MODES:
            accuracy = pooled.get(f"{mode}|{case}", {}).get("accuracy")
            cells.append("n/a" if accuracy is None else f"{accuracy:.3f}")
        for mode in MODES[1:]:
            pair = paired.get(f"{case}|{mode}")
            cells.append(
                "n/a"
                if pair is None
                else f"{pair['wins']}-{pair['losses']}, p={pair['p_value']:.3f}"
            )
        cells.append(
            "/".join(
                str(pooled.get(f"{mode}|{case}", {}).get("empty", 0)) for mode in MODES
            )
        )
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## Quality gate")
    lines.append("")
    lines.append("Paired verdict (gate): a mode fails only on a significant net loss.")
    if gate_ok:
        lines.append("PASS")
    else:
        lines.append("FAIL:")
        lines.extend(f"- {failure}" for failure in gate_failures)
    lines.append("")
    lines.append(
        "Point-estimate verdict (informational, the strict pre-v4 reading): "
        "pooled per-case accuracy never below off."
    )
    if gate_detail["point_estimate_ok"]:
        lines.append("PASS")
    else:
        lines.append("FAIL:")
        lines.extend(
            f"- {failure}" for failure in gate_detail["point_estimate_failures"]
        )
    lines.append("")
    lines.append(
        "Non-answer invariant (gate): no adaptive mode delivers more "
        "non-answers than off."
    )
    lines.append("PASS" if gate_detail["ramble_rate_ok"] else "FAIL")
    lines.append("")
    lines.append("## Reliability (transport and gateway errors, not answer quality)")
    lines.append("")
    lines.append("| mode | requests | errors | error rate | verdict |")
    lines.append("|---|---|---|---|---|")
    for mode in MODES:
        entry = reliability[mode]
        lines.append(
            f"| {mode} | {entry['requests']} | {entry['errors']} "
            f"| {entry['error_rate']} | {entry['verdict']} |"
        )
    lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")


def load_rows(rows_dir: Path, receipt: dict) -> list[dict]:
    """Load a finished run's rows for re-judging, restoring the level of each
    row when the run predates the per-row concurrency field."""
    rows = [
        json.loads(line)
        for line in (rows_dir / "rows.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if rows and "concurrency" not in rows[0]:
        per_level = len(receipt["cases"]) * len(receipt["modes"]) * int(receipt["runs"])
        ladder = [int(level) for level in receipt["concurrency_ladder"]]
        for index, row in enumerate(rows):
            row["concurrency"] = ladder[min(index // per_level, len(ladder) - 1)]
    return rows


def summarise_by_level(rows: list[dict]) -> dict[tuple[str, str, int], dict]:
    """One summary per (mode, case, concurrency) bucket."""
    summaries: dict[tuple[str, str, int], dict] = {}
    for mode in MODES:
        for case in sorted({row["case"] for row in rows}):
            for level in sorted({row["concurrency"] for row in rows}):
                bucket = [
                    row
                    for row in rows
                    if row["mode"] == mode
                    and row["case"] == case
                    and row["concurrency"] == level
                ]
                summaries[(mode, case, level)] = summarise(bucket)
    return summaries


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Adaptive inference A/B harness (v2 runtime)"
    )
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--runs", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument(
        "--concurrency",
        default=DEFAULT_CONCURRENCY,
        help="comma-separated concurrency ladder",
    )
    parser.add_argument("--decompose-tasks", action="store_true")
    parser.add_argument("--output", default="/tmp/adaptive")
    parser.add_argument(
        "--from-rows",
        help="re-judge a finished run: directory holding rows.jsonl "
        "and adaptive-report.json; no request is sent",
    )
    args = parser.parse_args()
    out_dir = Path(args.output)

    if args.from_rows:
        rows_dir = Path(args.from_rows)
        old_report = json.loads((rows_dir / "adaptive-report.json").read_text())
        receipt = dict(old_report["receipt"])
        receipt["rejudged_from"] = str(rows_dir)
        receipt["rejudged_harness_version"] = HARNESS_VERSION
        rows = load_rows(rows_dir, receipt)
        walls = {
            int(level): float(wall)
            for level, wall in old_report["wall_secs_by_concurrency"].items()
        }
        summaries = summarise_by_level(rows)
    else:
        if not args.base_url or not args.model:
            parser.error(
                "--base-url and --model are required unless --from-rows is given"
            )
        base_url = args.base_url.rstrip("/")
        cases = build_cases()
        if args.decompose_tasks:
            cases.append(build_decompose_case())

        rng = random.Random(args.seed)
        for case in cases:
            for mode in MODES:
                for _ in range(args.warmup):
                    run_one(base_url, args.model, case, mode, -1)

        rows = []
        walls = {}
        summaries = {}
        ladder = [int(level) for level in args.concurrency.split(",") if level.strip()]
        for concurrency in ladder:
            level_rows, wall = run_matrix(
                base_url, args.model, cases, args.runs, concurrency, rng
            )
            rows.extend(level_rows)
            walls[concurrency] = wall
            for case in cases:
                for mode in MODES:
                    bucket = [
                        row
                        for row in level_rows
                        if row["case"] == case["name"] and row["mode"] == mode
                    ]
                    summaries[(mode, case["name"], concurrency)] = summarise(bucket)

        receipt = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "harness_version": HARNESS_VERSION,
            "blazar_version": server_version(base_url),
            "base_url": base_url,
            "model": args.model,
            "runs": args.runs,
            "warmup": args.warmup,
            "seed": args.seed,
            "concurrency_ladder": ladder,
            "cases": [case["name"] for case in cases],
            "modes": list(MODES),
            "python": sys.version.split()[0],
        }

    gate_ok, gate_failures, gate_detail = quality_gate(rows)
    reliability = reliability_summary(rows)
    write_outputs(
        out_dir,
        receipt,
        rows,
        summaries,
        walls,
        gate_ok,
        gate_failures,
        gate_detail,
        reliability,
    )

    print(f"wrote {out_dir}/adaptive-report.json, rows.jsonl, summary.csv, report.md")
    if gate_ok:
        print("quality gate: PASS (no significant paired loss, no extra non-answers)")
        return 0
    print("quality gate: FAIL")
    for failure in gate_failures:
        print(f"  - {failure}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
