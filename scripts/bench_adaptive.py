#!/usr/bin/env python3
"""Adaptive inference A/B harness for the v2 runtime.

Runs one served model over a fixed task set in all three adaptive modes
(off / auto / deep), on a concurrency ladder, and reports quality,
latency, token and call-count deltas alongside the raw receipts.

Design notes:
- Two wire formats, one per run. The default streams every request:
  TTFT is the time to the first SSE data line, total the time to
  [DONE], and the adaptive modes stream whatever the gateway's plan
  produces (legacy stream for direct-only plans, buffered-then-SSE once
  an adaptive stage ran). A passing stream is released untouched, so a
  streamed run exercises only the tail recovery.
  `--no-stream` sends buffered requests instead: those run the whole
  ladder (repair, sampling, thinking, search) under the live admission
  verdict and carry a per-stage cost ledger, so that is the format that
  measures admission and economics. TTFT is not observable there.
- Every mode pins X-Blazar-Adaptive explicitly: the server default arms
  auto on local lanes, so an unpinned "off" run would silently measure
  auto. A receipt whose own mode differs from the pin is counted as a
  pin mismatch and fails the run.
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
- Normal-request release gates: the requests a mode answered without
  escalating (no receipt, or a receipt with one round) are its normal
  traffic. Against off, on the same (case, run) blocks, their p50 latency
  may not regress by more than 3%, their p95 by more than 5%, nor their
  throughput index (concurrency / mean latency) by more than 3%. A ratio
  inside its limit is "pass" only when a paired bootstrap puts its whole
  95% interval inside the limit as well; inside the limit but not proven is
  "unproven" (the run was too small to show no-harm), beyond the limit is
  "fail" and fails the run.
- Compute economics: cost per independently accepted answer = everything
  the run spent (model calls, tokens, engine time) divided by the answers
  the deterministic checkers accepted, per mode pooled over the ladder;
  plus the extra calls each successful recovery cost.
- Recovery-eligible pairs: the (case, run) pairs where off failed the
  checker or delivered a non-answer. When there are none, the run cannot
  demonstrate recovery value and says so instead of claiming it.
- A run key (harness version, model, Blazar version, cases, runs, warmup,
  seed, ladder, wire format) identifies one measurement. `--reuse-from DIR`
  re-judges an earlier artifact with the same key instead of spending the
  GPU again; `--from-rows DIR` re-judges any finished run.

Run `python3 scripts/bench_adaptive_selftest.py` after changing anything
here: it exercises every verdict branch without a server.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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

HARNESS_VERSION = "6"
ADAPTIVE_HEADER = "X-Blazar-Adaptive"
# Recovered streams carry their receipt as an SSE comment line.
RECEIPT_COMMENT = "x-blazar-adaptive-result"
MODES = ("off", "auto", "deep")
DEFAULT_CONCURRENCY = "1,2,4,8"
REQUEST_TIMEOUT_SECS = 150.0
# A paired loss counts against an adaptive mode only at this confidence.
SIGNIFICANCE = 0.05
# Normal-request no-harm limits against off (a ratio of 1.0 is parity).
RELEASE_LIMITS = {
    "p50_latency_ratio": 1.03,
    "p95_latency_ratio": 1.05,
    "throughput_ratio": 0.97,
}
# Below this many normal samples on either side a gate is "unproven", not
# passed: a handful of requests cannot show that nothing regressed.
MIN_GATE_SAMPLES = 20
BOOTSTRAP_RESAMPLES = 400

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

LATENCY_QUANTILES = (
    (0.50, "p50"),
    (0.90, "p90"),
    (0.95, "p95"),
    (0.99, "p99"),
)
CSV_COLUMNS = (
    "runs",
    "errors",
    "accuracy",
    "ttft_p50_ms",
    "ttft_p90_ms",
    "ttft_p95_ms",
    "ttft_p99_ms",
    "latency_mean_ms",
    "latency_p50_ms",
    "latency_p90_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "normal",
    "normal_latency_p50_ms",
    "normal_latency_p95_ms",
    "normal_throughput_req_per_s",
    "decode_rows",
    "decode_tok_per_s",
    "calls_mean",
    "calls_total",
    "accepted",
    "calls_per_accepted",
    "completion_tokens_per_accepted",
    "escalated",
    "extra_calls",
    "prompt_tokens_mean",
    "completion_tokens_mean",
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


def request_body(model: str, case: dict, stream: bool) -> dict:
    """Build the chat request for one task in the run's wire format."""
    body: dict = {
        "model": model,
        "stream": stream,
        "temperature": 0.2,
        "messages": [{"role": "user", "content": case["prompt"]}],
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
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


def _int(text: str | None) -> int | None:
    if text is None or text == "":
        return None
    try:
        return int(text)
    except ValueError:
        return None


def parse_receipt(receipt: str | None) -> dict | None:
    """Split a receipt into its fields, or None when the request carried none.

    Every value is a bare token, so whitespace separates the fields. The
    stage ledger (`stages=name:wall_ms[/prompt/completion],...`) becomes a
    list of per-stage charges; the admission verdict splits into its band
    and the reading that set it.
    """
    if not receipt:
        return None
    fields: dict = {}
    for token in receipt.split():
        key, sep, value = token.partition("=")
        if sep:
            fields[key] = value
    stages: list[dict] = []
    for item in fields.get("stages", "").split(","):
        if not item:
            continue
        name, _, rest = item.partition(":")
        wall, _, tokens = rest.partition("/")
        prompt, _, completion = tokens.partition("/")
        stages.append(
            {
                "name": name,
                "wall_ms": _int(wall),
                "prompt_tokens": _int(prompt),
                "completion_tokens": _int(completion),
            }
        )
    fields["stages"] = stages
    fields["calls"] = _int(fields.get("calls"))
    fields["elapsed_ms"] = _int(fields.get("elapsed_ms"))
    fields["engine_ms"] = _int(fields.get("engine_ms"))
    fields["accepted"] = {"yes": True, "no": False}.get(fields.get("accepted"))
    fields["route"] = fields.get("route", "").split(">") if "route" in fields else []
    admission = fields.get("admission")
    fields["admission_band"] = None
    fields["admission_reading"] = None
    if admission is not None and admission != "n/a":
        band, _, reading = admission.partition(":")
        fields["admission_band"] = band
        fields["admission_reading"] = reading or None
    return fields


def receipt_fields(row: dict) -> dict:
    """The parsed receipt of a row, parsed on the fly for rows that
    predate the stored form; an empty dict when there is no receipt."""
    fields = row.get("receipt_fields")
    if fields is None:
        fields = parse_receipt(row.get("receipt"))
        if fields is not None:
            row["receipt_fields"] = fields
    return fields or {}


def classify_row(row: dict) -> str:
    """`error`, `escalated` (the ladder spent rounds beyond the first) or
    `normal`; a request without a receipt ran the single-round path."""
    if row.get("error") is not None:
        return "error"
    fields = receipt_fields(row)
    if (fields.get("calls") or 0) > 1 or len(fields.get("route") or []) > 1:
        return "escalated"
    return "normal"


def effective_calls(row: dict) -> int:
    """Model rounds a row cost: the receipt's count, else one (no receipt
    means the plain single-round path answered)."""
    calls = row.get("calls")
    return calls if calls is not None else 1


def mode_pin_honoured(row: dict) -> bool:
    """False when the receipt says another mode answered than the pin asked."""
    receipt_mode = receipt_fields(row).get("mode")
    return receipt_mode is None or receipt_mode == row["mode"]


def read_stream(response, row: dict, started: float) -> None:
    """Consume one SSE response into the row."""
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


def read_buffered(response, row: dict, started: float) -> None:
    """Consume one buffered JSON completion into the row."""
    raw = response.read()
    row["total_ms"] = round((time.monotonic() - started) * 1000.0, 1)
    try:
        body = json.loads(raw.decode("utf-8", "replace"))
    except (json.JSONDecodeError, ValueError):
        row["error"] = f"non-JSON body: {raw[:200]!r}"
        return
    if not isinstance(body, dict):
        row["error"] = "non-object body"
        return
    if body.get("error"):
        row["error"] = f"gateway error: {str(body['error'])[:400]}"
        return
    choices = body.get("choices") or []
    message = (choices[0].get("message") or {}) if choices else {}
    content = message.get("content")
    row["content"] = content if isinstance(content, str) else ""
    usage = body.get("usage")
    if isinstance(usage, dict):
        row["prompt_tokens"] = usage.get("prompt_tokens")
        row["completion_tokens"] = usage.get("completion_tokens")


def run_one(
    base_url: str,
    model: str,
    case: dict,
    mode: str,
    run: int,
    stream: bool = True,
    timeout: float = REQUEST_TIMEOUT_SECS,
) -> dict:
    """One request in the run's wire format; returns a result row."""
    body = request_body(model, case, stream)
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
        "request_mode": "stream" if stream else "buffered",
        "ttft_ms": None,
        "total_ms": None,
        "status": None,
        "calls": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "receipt": None,
        "receipt_fields": None,
        "accepted": None,
        "admission": None,
        "engine_ms": None,
        "ok": None,
        "content": "",
        "error": None,
    }
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            row["status"] = response.status
            row["receipt"] = response.headers.get("x-blazar-adaptive-result")
            if stream:
                read_stream(response, row, started)
            else:
                read_buffered(response, row, started)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:400]
        row["status"] = exc.code
        row["total_ms"] = round((time.monotonic() - started) * 1000.0, 1)
        row["error"] = f"HTTP {exc.code}: {detail}"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        row["total_ms"] = round((time.monotonic() - started) * 1000.0, 1)
        row["error"] = f"transport: {exc}"
    fields = parse_receipt(row["receipt"])
    row["receipt_fields"] = fields
    if fields is not None:
        row["calls"] = fields["calls"]
        row["accepted"] = fields["accepted"]
        row["engine_ms"] = fields["engine_ms"]
        row["admission"] = fields.get("admission")
    if row["error"] is None:
        row["ok"] = check_answer(case, row["content"])
    row["content"] = row["content"][:160]
    return row


def nearest_rank(ordered: list[float], fraction: float) -> float:
    """Nearest-rank quantile of an already sorted, non-empty list."""
    rank = max(1, min(len(ordered), round(fraction * len(ordered))))
    return ordered[rank - 1]


def percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile of a non-empty list, in milliseconds."""
    return round(nearest_rank(sorted(values), fraction), 1)


def decode_parts(row: dict) -> tuple[int, float] | None:
    """Completion tokens and the seconds spent after the first token, for a
    streamed row that reported usage; None for every other row. Rates are
    pooled over these parts rather than averaged per row, so a row whose
    tokens land in one flush cannot dominate the decode figure."""
    ttft, total, tokens = (
        row.get("ttft_ms"),
        row.get("total_ms"),
        row.get("completion_tokens"),
    )
    if not ttft or not total or not tokens or total <= ttft:
        return None
    return int(tokens), (float(total) - float(ttft)) / 1000.0


def decode_rate(rows: list[dict]) -> tuple[int, float | None]:
    """(rows that could report, pooled completion tokens per second after
    the first token) over the given rows."""
    parts = [part for part in (decode_parts(row) for row in rows) if part is not None]
    if not parts:
        return 0, None
    seconds = sum(elapsed for _, elapsed in parts)
    tokens = sum(count for count, _ in parts)
    return len(parts), (tokens / seconds if seconds > 0 else None)


def _mean(values: list[float], digits: int) -> float | None:
    return round(statistics.fmean(values), digits) if values else None


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or not denominator:
        return None
    return round(numerator / denominator, 3)


def economics_of(rows: list[dict]) -> dict:
    """What a set of rows spent and what it got: the cost per answer the
    deterministic checkers accepted, counted over everything the rows
    spent, failures included."""
    answered = [row for row in rows if row.get("error") is None]
    judged = [row for row in answered if row.get("ok") is not None]
    accepted = [row for row in judged if row["ok"]]
    escalated = [row for row in answered if classify_row(row) == "escalated"]
    rescued = [row for row in escalated if row.get("ok") is True]
    calls_total = sum(effective_calls(row) for row in answered)
    prompt_total = sum(row.get("prompt_tokens") or 0 for row in answered)
    completion_total = sum(row.get("completion_tokens") or 0 for row in answered)
    engine_ms = [
        float(row["engine_ms"]) for row in answered if row.get("engine_ms") is not None
    ]
    extra_calls = sum(effective_calls(row) - 1 for row in escalated)
    count = len(accepted)
    return {
        "answered": len(answered),
        "judged": len(judged),
        "accepted": count,
        "accuracy": round(count / len(judged), 3) if judged else None,
        "calls_total": calls_total,
        "calls_per_accepted": _ratio(calls_total, count),
        "prompt_tokens_total": prompt_total,
        "prompt_tokens_per_accepted": _ratio(prompt_total, count),
        "completion_tokens_total": completion_total,
        "completion_tokens_per_accepted": _ratio(completion_total, count),
        "engine_ms_total": int(sum(engine_ms)) if engine_ms else None,
        "engine_ms_rows": len(engine_ms),
        "engine_ms_per_accepted": (
            _ratio(sum(engine_ms), count) if engine_ms else None
        ),
        "escalated": len(escalated),
        "extra_calls": extra_calls,
        "rescued": len(rescued),
        "extra_calls_per_rescue": _ratio(extra_calls, len(rescued)),
    }


def summarise(rows: list[dict]) -> dict:
    """Aggregate one bucket of rows: a mode and case at one level, or every
    case of a mode at one level."""
    measured = [row for row in rows if row.get("error") is None]
    errors = len(rows) - len(measured)
    checked = [row for row in measured if row.get("ok") is not None]
    ttfts = [
        float(row["ttft_ms"]) for row in measured if row.get("ttft_ms") is not None
    ]
    totals = [float(row["total_ms"]) for row in measured]
    calls = [row["calls"] for row in measured if row.get("calls") is not None]
    prompt_tokens = [
        row["prompt_tokens"] for row in measured if row.get("prompt_tokens")
    ]
    completion_tokens = [
        row["completion_tokens"] for row in measured if row.get("completion_tokens")
    ]
    normal = [row for row in measured if classify_row(row) == "normal"]
    normal_totals = [float(row["total_ms"]) for row in normal]
    decode_rows, decode_tok_per_s = decode_rate(measured)
    level = rows[0].get("concurrency") if rows else None
    summary: dict = {
        "runs": len(rows),
        "errors": errors,
        "accuracy": None,
        "ttft_p50_ms": None,
        "ttft_p90_ms": None,
        "ttft_p95_ms": None,
        "ttft_p99_ms": None,
        "latency_mean_ms": _mean(totals, 1),
        "latency_p50_ms": None,
        "latency_p90_ms": None,
        "latency_p95_ms": None,
        "latency_p99_ms": None,
        "normal": len(normal),
        "normal_latency_mean_ms": _mean(normal_totals, 1),
        "normal_latency_p50_ms": None,
        "normal_latency_p95_ms": None,
        "normal_throughput_req_per_s": None,
        "decode_rows": decode_rows,
        "decode_tok_per_s": decode_tok_per_s,
        "calls_mean": None,
        "prompt_tokens_mean": None,
        "completion_tokens_mean": None,
    }
    if checked:
        summary["accuracy"] = round(
            sum(1 for row in checked if row["ok"]) / len(checked), 3
        )
    if ttfts:
        for quantile, label in LATENCY_QUANTILES:
            summary[f"ttft_{label}_ms"] = percentile(ttfts, quantile)
    if totals:
        for quantile, label in LATENCY_QUANTILES:
            summary[f"latency_{label}_ms"] = percentile(totals, quantile)
    if normal_totals:
        summary["normal_latency_p50_ms"] = percentile(normal_totals, 0.50)
        summary["normal_latency_p95_ms"] = percentile(normal_totals, 0.95)
        if level:
            summary["normal_throughput_req_per_s"] = round(
                level * 1000.0 / statistics.fmean(normal_totals), 2
            )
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
    summary.update(economics_of(rows))
    return summary


def server_version(base_url: str) -> str:
    """Best-effort server version for the reproducibility receipt.

    `/api/version` names the daemon's own package version as
    `blazar_version`; its `version` key is the emulated ollama API level,
    which says nothing about the build under test, so it is only a
    fallback. `/health` and `/api/about` are kept for older daemons.
    """
    for path in ("/api/version", "/health", "/api/about"):
        try:
            with urllib.request.urlopen(f"{base_url}{path}", timeout=10.0) as response:
                try:
                    payload = json.loads(response.read().decode("utf-8"))
                except (json.JSONDecodeError, ValueError):
                    continue
                for key in ("blazar_version", "version", "build"):
                    if key in payload:
                        return str(payload[key])
        except (urllib.error.URLError, OSError):
            continue
    return "unknown"


def fetch_stats(base_url: str) -> list | None:
    """Best-effort snapshot of the lane's own lifetime accounting
    (`GET /api/adaptive/stats`, its `pairs` list); None when the endpoint
    is absent or behind a key this run does not hold."""
    try:
        with urllib.request.urlopen(
            f"{base_url}/api/adaptive/stats", timeout=10.0
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, json.JSONDecodeError, ValueError):
        return None
    pairs = payload.get("pairs") if isinstance(payload, dict) else None
    return pairs if isinstance(pairs, list) else None


def stats_delta(before: list | None, after: list | None) -> dict | None:
    """Per (model, task family): what the run added to the lane's lifetime
    counters, and the lifetime cost per accepted answer. A pair the "before"
    snapshot did not hold reports its whole lifetime, flagged as such."""
    if not isinstance(after, list):
        return None
    index = {
        (pair.get("model"), pair.get("task_family")): pair
        for pair in before or []
        if isinstance(pair, dict)
    }
    delta: dict = {}
    for pair in after:
        if not isinstance(pair, dict):
            continue
        key = f"{pair.get('model')}|{pair.get('task_family')}"
        base = index.get((pair.get("model"), pair.get("task_family")))
        counters = {
            name: value
            for name, value in pair.items()
            if isinstance(value, int) and not isinstance(value, bool)
        }
        accepted = pair.get("accepted")
        delta[key] = {
            "since": "run" if base else "daemon_start",
            "counters": {
                name: value - base.get(name, 0) if base else value
                for name, value in counters.items()
            },
            "lifetime_cost_per_accepted_answer": {
                name: round(value / accepted, 2)
                for name, value in counters.items()
                if name != "accepted"
            }
            if accepted
            else None,
        }
    return delta


def run_matrix(
    base_url: str,
    model: str,
    cases: list[dict],
    runs: int,
    concurrency: int,
    rng: random.Random,
    stream: bool = True,
    timeout: float = REQUEST_TIMEOUT_SECS,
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
        rows = list(
            pool.map(
                lambda job: run_one(
                    base_url, model, *job, stream=stream, timeout=timeout
                ),
                jobs,
            )
        )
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


def rescue_p_value(wins: int, losses: int) -> float:
    """Exact one-sided sign-test p-value of seeing `wins` or more rescues.

    Under the null that a mode does no better than a coin flip on the pairs
    where off failed, its rescue count is Binomial(wins + losses, 1/2); this
    is the upper tail of that count, the mirror image of `sign_test_p`.
    """
    return sign_test_p(wins, losses)


def row_passed(row: dict) -> bool | None:
    """True for a correct answer, False for a wrong or empty one, None when
    the row cannot judge quality (transport error or no checker)."""
    if row.get("error") is not None or row.get("ok") is None:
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
        if row.get("error") is not None:
            continue
        bucket["answered"] += 1
        bucket["empty"] += 1 if not row["content"].strip() else 0
        if row.get("ok") is None:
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
    """Transport and gateway errors, accounted apart from answer quality,
    plus the receipts that named another mode than the pin asked for."""
    summary: dict[str, dict] = {}
    for mode in MODES:
        mode_rows = [row for row in rows if row["mode"] == mode]
        errors = sum(1 for row in mode_rows if row.get("error") is not None)
        mismatches = sum(1 for row in mode_rows if not mode_pin_honoured(row))
        summary[mode] = {
            "requests": len(mode_rows),
            "errors": errors,
            "error_rate": round(errors / len(mode_rows), 3) if mode_rows else None,
            "statuses": sorted(
                {
                    str(row.get("status"))
                    for row in mode_rows
                    if row.get("error") is not None
                }
            ),
            "pin_mismatches": mismatches,
        }
    summary["off"]["verdict"] = "baseline"
    off_errors = summary["off"]["errors"]
    for mode in MODES[1:]:
        if summary[mode]["pin_mismatches"]:
            summary[mode]["verdict"] = "mode pin not honoured"
        else:
            summary[mode]["verdict"] = (
                "ok"
                if summary[mode]["errors"] <= off_errors
                else "more errors than off"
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


def normal_blocks(rows: list[dict], mode: str, level: int | None) -> dict:
    """Latencies of a mode's normal requests, grouped by the (case, run,
    level) block every mode shares; `level` None pools the ladder, and a
    pooled block still keeps its level so two latency scales are never
    averaged into one."""
    blocks: dict[tuple[str, int, int], list[float]] = {}
    for row in rows:
        if row["mode"] != mode or classify_row(row) != "normal":
            continue
        if level is not None and row["concurrency"] != level:
            continue
        key = (row["case"], row["run"], row["concurrency"])
        blocks.setdefault(key, []).append(float(row["total_ms"]))
    return blocks


def block_ratio_bounds(
    blocks_num: dict, blocks_den: dict, stat, resamples: int, rng: random.Random
) -> list[float] | None:
    """Paired bootstrap of a statistic's ratio: resample the shared
    (case, run) blocks with replacement and return the sorted ratios, or
    None when a resample leaves a side empty."""
    keys = sorted(set(blocks_num) & set(blocks_den))
    if not keys:
        return None
    ratios: list[float] = []
    for _ in range(resamples):
        drawn = [keys[rng.randrange(len(keys))] for _ in keys]
        num = [value for key in drawn for value in blocks_num[key]]
        den = [value for key in drawn for value in blocks_den[key]]
        if not num or not den:
            return None
        denominator = stat(den)
        if denominator <= 0:
            return None
        ratios.append(stat(num) / denominator)
    return sorted(ratios)


def paired_ratio_bounds(
    ratios: list[float], stat, resamples: int, rng: random.Random
) -> list[float] | None:
    """Paired bootstrap of a statistic over per-block ratios: resample the
    ratios with replacement, one draw per block, and return the sorted
    statistics; None without a ratio to draw."""
    if not ratios:
        return None
    return sorted(
        stat([ratios[rng.randrange(len(ratios))] for _ in ratios])
        for _ in range(resamples)
    )


def gate_metric(
    ratio: float | None, limit: float, harmful: str, bounds: list[float] | None
) -> dict:
    """Verdict one ratio against its limit: `fail` beyond the limit, `pass`
    only when the bootstrap interval sits inside it too, else `unproven`."""
    entry: dict = {"ratio": None, "limit": limit, "ci95": None, "verdict": "unproven"}
    if ratio is None or ratio <= 0:
        return entry
    entry["ratio"] = round(ratio, 4)
    if bounds:
        low, high = nearest_rank(bounds, 0.025), nearest_rank(bounds, 0.975)
        entry["ci95"] = [round(low, 4), round(high, 4)]
    beyond = ratio > limit if harmful == "above" else ratio < limit
    if beyond:
        entry["verdict"] = "fail"
        return entry
    if bounds:
        low, high = entry["ci95"]
        inside = high <= limit if harmful == "above" else low >= limit
        entry["verdict"] = "pass" if inside else "unproven"
    return entry


def _gate_one_side(
    rows: list[dict], mode: str, level: int | None, rng: random.Random
) -> tuple[dict | None, list[float]]:
    """The three release metrics of one mode against off, on one level or
    pooled; returns the entry and the throughput ratio it measured, or
    None when the mode sent no row into this scope."""
    if not any(
        row["mode"] == mode and (level is None or row["concurrency"] == level)
        for row in rows
    ):
        return None, []
    mode_blocks = normal_blocks(rows, mode, level)
    off_blocks = normal_blocks(rows, "off", level)
    # Paired comparison: a block counts only when BOTH modes answered it
    # with a normal request, and the point estimate reads exactly the
    # blocks its interval is resampled from (a mode that escalates a
    # block would otherwise shift the estimate off its own interval).
    shared = sorted(set(mode_blocks) & set(off_blocks))
    mode_blocks = {key: mode_blocks[key] for key in shared}
    off_blocks = {key: off_blocks[key] for key in shared}
    mode_values = [value for values in mode_blocks.values() for value in values]
    off_values = [value for values in off_blocks.values() for value in values]
    entry: dict = {
        "normal_samples": [len(mode_values), len(off_values)],
        "verdict": "unproven",
        "p50_latency": gate_metric(
            None, RELEASE_LIMITS["p50_latency_ratio"], "above", None
        ),
        "p95_latency": gate_metric(
            None, RELEASE_LIMITS["p95_latency_ratio"], "above", None
        ),
        "throughput": gate_metric(
            None, RELEASE_LIMITS["throughput_ratio"], "below", None
        ),
    }
    if len(mode_values) < MIN_GATE_SAMPLES or len(off_values) < MIN_GATE_SAMPLES:
        entry["reason"] = f"fewer than {MIN_GATE_SAMPLES} normal samples on a side"
        return entry, []
    verdicts: dict[str, dict] = {}
    for name, stat, limit, harmful, inverted in (
        (
            "p50_latency",
            lambda values: nearest_rank(sorted(values), 0.5),
            RELEASE_LIMITS["p50_latency_ratio"],
            "above",
            False,
        ),
        (
            "p95_latency",
            lambda values: nearest_rank(sorted(values), 0.95),
            RELEASE_LIMITS["p95_latency_ratio"],
            "above",
            False,
        ),
        (
            "throughput",
            statistics.fmean,
            RELEASE_LIMITS["throughput_ratio"],
            "below",
            True,
        ),
    ):
        if inverted:
            # Throughput index = concurrency / mean latency: the ratio of
            # the two means read the other way round, interval included.
            ratio = _safe_div(stat(off_values), stat(mode_values))
            bounds = block_ratio_bounds(
                mode_blocks, off_blocks, stat, BOOTSTRAP_RESAMPLES, rng
            )
            bounds = [1.0 / bound for bound in reversed(bounds)] if bounds else None
        else:
            # A latency quantile is read per pair: the quantile of the
            # per-block ratios. The ratio of two pooled quantiles would
            # jump whenever the task mix puts the two medians on opposite
            # sides of a gap between short and long tasks.
            per_block = {
                key: _safe_div(stat(mode_blocks[key]), stat(off_blocks[key]))
                for key in mode_blocks
            }
            ratios = [value for value in per_block.values() if value is not None]
            ratio = stat(ratios) if ratios else None
            bounds = paired_ratio_bounds(
                [value for value in per_block.values() if value is not None],
                stat,
                BOOTSTRAP_RESAMPLES,
                rng,
            )
        verdicts[name] = gate_metric(ratio, limit, harmful, bounds)
    entry.update(verdicts)
    seen = {verdict["verdict"] for verdict in verdicts.values()}
    entry["verdict"] = (
        "fail" if "fail" in seen else "unproven" if "unproven" in seen else "pass"
    )
    return entry, [verdicts["throughput"]["ratio"]]


def _safe_div(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator > 0 else None


def release_gates(rows: list[dict], seed: int) -> dict:
    """Normal-request no-harm gates against off: every concurrency level
    on its own, then the ladder pooled. Fails only on a `fail` verdict;
    `unproven` entries are listed so the run can be enlarged."""
    rng = random.Random(seed)
    result: dict = {
        "thresholds": {
            **RELEASE_LIMITS,
            "min_samples": MIN_GATE_SAMPLES,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        },
        "ok": True,
        "failures": [],
        "unproven": [],
        "levels": {},
        "pooled": {},
    }
    throughput_ratios: dict[str, list[float]] = {mode: [] for mode in MODES[1:]}
    levels = sorted({row["concurrency"] for row in rows})
    scopes = [("levels", str(level), level) for level in levels] + [
        ("pooled", "all", None)
    ]
    for scope, label, level in scopes:
        title = "all levels" if level is None else f"c{label}"
        for mode in MODES[1:]:
            entry, ratio = _gate_one_side(rows, mode, level, rng)
            if entry is None:
                continue
            if level is not None and ratio:
                throughput_ratios[mode].append(ratio[0])
            result[scope].setdefault(label, {})[mode] = entry
            for metric in ("p50_latency", "p95_latency", "throughput"):
                verdict = entry[metric]
                if verdict["verdict"] == "fail":
                    result["failures"].append(
                        f"{title} {mode} {metric} ratio {verdict['ratio']} "
                        f"beyond the limit {verdict['limit']}"
                    )
                elif verdict["verdict"] == "unproven":
                    result["unproven"].append(
                        f"{title} {mode} {metric}: "
                        + (entry.get("reason") or "inside the limit, interval too wide")
                    )
    for mode, ratios in throughput_ratios.items():
        if ratios:
            pooled_mode = result["pooled"]["all"][mode]
            pooled_mode["throughput_ratio_geometric_mean"] = round(
                math.exp(statistics.fmean(math.log(ratio) for ratio in ratios)), 4
            )
    result["ok"] = not result["failures"]
    return result


def _baseline_failed(row: dict) -> bool:
    """Off's failure on a pair: a wrong checked answer or a non-answer."""
    if row.get("error") is not None:
        return False
    return row.get("ok") is False or (
        row.get("ok") is None and not row["content"].strip()
    )


def _row_succeeded(row: dict) -> bool:
    if row.get("ok") is None:
        return bool(row["content"].strip())
    return bool(row["ok"])


def recovery_report(rows: list[dict]) -> dict:
    """What the adaptive modes did on the pairs where off failed: the only
    requests on which recovery can be demonstrated."""
    by_pair: dict[tuple[int, str, int], dict[str, dict]] = {}
    for row in rows:
        by_pair.setdefault((row["concurrency"], row["case"], row["run"]), {})[
            row["mode"]
        ] = row
    eligible = [
        modes
        for modes in by_pair.values()
        if "off" in modes and _baseline_failed(modes["off"])
    ]
    report: dict = {"eligible_pairs": len(eligible), "modes": {}}
    for mode in MODES[1:]:
        wins = losses = unanswered = extra_calls = 0
        for modes in eligible:
            row = modes.get(mode)
            if row is None or row.get("error") is not None:
                unanswered += 1
                continue
            if _row_succeeded(row):
                wins += 1
            else:
                losses += 1
            extra_calls += effective_calls(row) - 1
        p_value = rescue_p_value(wins, losses)
        report["modes"][mode] = {
            "wins": wins,
            "losses": losses,
            "unanswered": unanswered,
            "p_value": round(p_value, 4),
            "supported": bool(eligible) and p_value < SIGNIFICANCE,
            "extra_calls": extra_calls,
            "extra_calls_per_win": _ratio(extra_calls, wins),
        }
    report["claim"] = (
        "measured on the eligible pairs"
        if eligible
        else "none: off never failed a checker or delivered a non-answer, "
        "so this run cannot demonstrate recovery value"
    )
    return report


def admission_summary(rows: list[dict]) -> dict:
    """Per mode: the admission verdicts the receipts carry, where the wall
    time went (stage ledger), and whether the lane's own `accepted` agrees
    with the independent checker."""
    summary: dict = {}
    for mode in MODES:
        answered = [
            row for row in rows if row["mode"] == mode and row.get("error") is None
        ]
        verdicts: dict[str, int] = {}
        stages: dict[str, list[dict]] = {}
        engine_ms: list[float] = []
        crosschecked = overclaims = underclaims = 0
        for row in answered:
            fields = receipt_fields(row)
            band = fields.get("admission_band")
            if band:
                reading = fields.get("admission_reading")
                label = f"{band}:{reading}" if reading else band
                verdicts[label] = verdicts.get(label, 0) + 1
            for stage in fields.get("stages") or []:
                stages.setdefault(stage["name"], []).append(stage)
            if fields.get("engine_ms") is not None:
                engine_ms.append(float(fields["engine_ms"]))
            if fields.get("accepted") is not None and row.get("ok") is not None:
                crosschecked += 1
                if fields["accepted"] and not row["ok"]:
                    overclaims += 1
                elif not fields["accepted"] and row["ok"]:
                    underclaims += 1
        summary[mode] = {
            "admission_verdicts": dict(sorted(verdicts.items())),
            "stages": {
                name: {
                    "rows": len(items),
                    "wall_ms_mean": _mean(
                        [
                            float(item["wall_ms"])
                            for item in items
                            if item["wall_ms"] is not None
                        ],
                        1,
                    ),
                    "prompt_tokens_mean": _mean(
                        [
                            float(item["prompt_tokens"])
                            for item in items
                            if item["prompt_tokens"] is not None
                        ],
                        1,
                    ),
                    "completion_tokens_mean": _mean(
                        [
                            float(item["completion_tokens"])
                            for item in items
                            if item["completion_tokens"] is not None
                        ],
                        1,
                    ),
                }
                for name, items in sorted(stages.items())
            },
            "engine_ms_mean": _mean(engine_ms, 1),
            "engine_ms_rows": len(engine_ms),
            "accepted_crosscheck": {
                "rows": crosschecked,
                "lane_accepted_checker_failed": overclaims,
                "lane_rejected_checker_passed": underclaims,
            },
        }
    return summary


def level_totals(rows: list[dict]) -> dict[str, dict]:
    """One summary per (mode, concurrency) over every case: the shape the
    level tables and the charts read."""
    totals: dict[str, dict] = {}
    for level in sorted({row["concurrency"] for row in rows}):
        for mode in MODES:
            totals[f"c{level}|{mode}"] = summarise(
                [
                    row
                    for row in rows
                    if row["concurrency"] == level and row["mode"] == mode
                ]
            )
    return totals


def run_key(fields: dict) -> str:
    """A short digest of everything that defines one measurement."""
    material = json.dumps(fields, sort_keys=True)
    return hashlib.sha256(material.encode()).hexdigest()[:16]


def find_reusable(root: Path, key: str) -> Path | None:
    """A finished run under ROOT (`*/adaptive-report.json`) with the same
    run key, if any."""
    for candidate in sorted(root.glob("*/adaptive-report.json")):
        try:
            receipt = json.loads(candidate.read_text()).get("receipt", {})
        except (OSError, json.JSONDecodeError, ValueError, AttributeError):
            continue
        if isinstance(receipt, dict) and receipt.get("run_key") == key:
            return candidate.parent
    return None


def build_report(
    rows: list[dict], receipt: dict, walls: dict[int, float], seed: int
) -> dict:
    """Every judgement of one run, from its rows alone."""
    gate_ok, gate_failures, gate_detail = quality_gate(rows)
    reliability = reliability_summary(rows)
    levels = sorted(walls)
    level_throughput: dict[str, dict] = {}
    for level in levels:
        level_rows = [row for row in rows if row["concurrency"] == level]
        wall = walls[level]
        tokens = sum(row.get("completion_tokens") or 0 for row in level_rows)
        level_throughput[str(level)] = {
            "requests": len(level_rows),
            "wall_secs": round(wall, 2),
            "req_per_s": round(len(level_rows) / wall, 3) if wall > 0 else None,
            "completion_tok_per_s": round(tokens / wall, 1) if wall > 0 else None,
        }
    economics = {
        mode: economics_of([row for row in rows if row["mode"] == mode])
        for mode in MODES
    }
    baseline = economics["off"].get("calls_per_accepted")
    for entry in economics.values():
        entry["calls_per_accepted_ratio_vs_off"] = _ratio(
            entry.get("calls_per_accepted"), baseline
        )
    return {
        "receipt": receipt,
        "level_totals": level_totals(rows),
        "wall_secs_by_concurrency": {
            str(level): round(walls[level], 2) for level in levels
        },
        "level_throughput": level_throughput,
        "quality_gate": {
            "ok": gate_ok,
            "failures": gate_failures,
            "paired": gate_detail["paired"],
            "ramble_rate_ok": gate_detail["ramble_rate_ok"],
            "point_estimate_ok": gate_detail["point_estimate_ok"],
            "point_estimate_failures": gate_detail["point_estimate_failures"],
            "pooled": gate_detail["pooled"],
        },
        "release_gates": release_gates(rows, seed),
        "economics": economics,
        "recovery": recovery_report(rows),
        "admission": admission_summary(rows),
        "reliability": reliability,
    }


def _text(value, digits: int = 1, suffix: str = "") -> str:
    """A table cell: n/a when absent, a fixed-precision number otherwise."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}{suffix}"
    return f"{value}{suffix}"


def _ratio_cell(verdict: dict) -> str:
    if verdict["ratio"] is None:
        return f"n/a ({verdict['verdict']})"
    if verdict["ci95"] is None:
        return f"{verdict['ratio']:.3f} ({verdict['verdict']})"
    low, high = verdict["ci95"]
    return f"{verdict['ratio']:.3f} [{low:.3f}, {high:.3f}] {verdict['verdict']}"


def render_markdown(report: dict) -> str:
    """The human-readable report: every judgement in the JSON, in order."""
    lines: list[str] = [
        "# Adaptive inference A/B run",
        "",
        "## Reproducibility receipt",
        "",
    ]
    for key, value in report["receipt"].items():
        lines.append(f"- **{key}**: {value}")
    lines.append("")
    summaries = report["summaries"]
    totals = report["level_totals"]
    throughput = report["level_throughput"]
    for level in sorted(report["wall_secs_by_concurrency"], key=int):
        wall = report["wall_secs_by_concurrency"][level]
        aggregate = throughput.get(level, {})
        lines.append(f"## Concurrency {level} (wall {wall:.1f} s)")
        lines.append("")
        lines.append(
            f"Every mode together at this level: {_text(aggregate.get('req_per_s'), 3)} req/s, "
            f"{_text(aggregate.get('completion_tok_per_s'), 1)} completion tok/s "
            f"over {_text(aggregate.get('requests'))} requests."
        )
        lines.append("")
        lines.append(
            "| mode | case | accuracy | TTFT p50/p95/p99 ms "
            "| latency p50/p90/p95/p99 ms | calls |"
        )
        lines.append("|---|---|---|---|---|---|")
        for key in sorted(
            summaries, key=lambda item: (int(item.split("|", 1)[0][1:]), item)
        ):
            summary = summaries[key]
            if key.split("|", 1)[0] != f"c{level}":
                continue
            _, mode, case = key.split("|", 2)
            accuracy = summary.get("accuracy")
            accuracy_text = "n/a" if accuracy is None else f"{accuracy:.3f}"
            ttft = f"{summary['ttft_p50_ms']}/{summary['ttft_p95_ms']}/{summary['ttft_p99_ms']}"
            latency = "/".join(
                _text(summary.get(f"latency_{label}_ms"))
                for _, label in LATENCY_QUANTILES
            )
            calls = summary.get("calls_mean")
            calls_text = "n/a" if calls is None else f"{calls:.2f}"
            lines.append(
                f"| {mode} | {case} | {accuracy_text} | {ttft} | {latency} | {calls_text} |"
            )
        lines.append("")
    lines.append("## Latency and throughput by level (every task of a mode pooled)")
    lines.append("")
    lines.append(
        "Normal = answered without escalation (no receipt, or a receipt with "
        "one round). Throughput index = concurrency / mean normal latency "
        "(Little's law under the level's shared load): compare modes within "
        "one level only. Decode rate = completion tokens per second after "
        "the first token (streamed rows that reported usage)."
    )
    lines.append("")
    lines.append(
        "| level | mode | normal | latency p50/p90/p95/p99 ms "
        "| TTFT p50/p95 ms | decode tok/s (rows) | throughput index |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for key in sorted(totals, key=lambda item: (int(item.split("|", 1)[0][1:]), item)):
        level, mode = key.split("|", 1)
        summary = totals[key]
        latency = "/".join(
            _text(summary.get(f"latency_{label}_ms")) for _, label in LATENCY_QUANTILES
        )
        ttft = (
            f"{_text(summary.get('ttft_p50_ms'))}/{_text(summary.get('ttft_p95_ms'))}"
        )
        decode = summary.get("decode_tok_per_s")
        decode_cell = (
            f"{_text(decode)} ({summary.get('decode_rows')})"
            if decode is not None
            else "n/a"
        )
        lines.append(
            f"| {level[1:]} | {mode} | {_text(summary.get('normal'))} | {latency} | {ttft} "
            f"| {decode_cell} "
            f"| {_text(summary.get('normal_throughput_req_per_s'), 2)} |"
        )
    lines.append("")
    lines.append("## Pooled quality (every concurrency level)")
    lines.append("")
    lines.append(
        "| case | off acc | auto acc | deep acc | auto pairs (W-L, p) "
        "| deep pairs (W-L, p) | non-answers off/auto/deep |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    pooled = report["quality_gate"]["pooled"]
    paired = report["quality_gate"]["paired"]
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
    gate = report["quality_gate"]
    lines.append("## Quality gate")
    lines.append("")
    lines.append("Paired verdict (gate): a mode fails only on a significant net loss.")
    if gate["ok"]:
        lines.append("PASS")
    else:
        lines.append("FAIL:")
        lines.extend(f"- {failure}" for failure in gate["failures"])
    lines.append("")
    lines.append(
        "Point-estimate verdict (informational, the strict pre-v4 reading): "
        "pooled per-case accuracy never below off."
    )
    if gate["point_estimate_ok"]:
        lines.append("PASS")
    else:
        lines.append("FAIL:")
        lines.extend(f"- {failure}" for failure in gate["point_estimate_failures"])
    lines.append("")
    lines.append(
        "Non-answer invariant (gate): no adaptive mode delivers more "
        "non-answers than off."
    )
    lines.append("PASS" if gate["ramble_rate_ok"] else "FAIL")
    lines.append("")
    lines.extend(render_release_section(report["release_gates"]))
    lines.extend(render_economics_section(report["economics"]))
    lines.extend(render_recovery_section(report["recovery"]))
    lines.extend(render_admission_section(report["admission"]))
    lines.extend(render_reliability_section(report["reliability"]))
    lines.extend(render_stats_section(report.get("server_stats")))
    if report.get("charts"):
        lines.append("## Charts")
        lines.append("")
        lines.extend(f"- `charts/{name}`" for name in report["charts"])
        lines.append("")
    return "\n".join(lines) + "\n"


def render_release_section(release: dict) -> list[str]:
    thresholds = release["thresholds"]
    lines = [
        "## Normal-request release gates (against off)",
        "",
        f"Normal-request latency p50 may regress by at most "
        f"{(thresholds['p50_latency_ratio'] - 1) * 100:.0f}%, p95 by at most "
        f"{(thresholds['p95_latency_ratio'] - 1) * 100:.0f}%, and the throughput index by at most "
        f"{(1 - thresholds['throughput_ratio']) * 100:.0f}%. A ratio inside its limit is "
        "`pass` only when a paired bootstrap over the shared (case, run) blocks puts "
        "its whole 95% interval inside the limit too; `unproven` means inside the "
        "limit but not shown (enlarge the run); `fail` fails the run.",
        "",
        "| scope | mode | normal n (mode/off) | p50 latency ratio [95% CI] "
        "| p95 latency ratio | throughput ratio | verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for scope, label in (("levels", "c{}"), ("pooled", "all levels")):
        for name, modes in release[scope].items():
            for mode, entry in modes.items():
                lines.append(
                    f"| {label.format(name) if scope == 'levels' else label} | {mode} "
                    f"| {entry['normal_samples'][0]}/{entry['normal_samples'][1]} "
                    f"| {_ratio_cell(entry['p50_latency'])} | {_ratio_cell(entry['p95_latency'])} "
                    f"| {_ratio_cell(entry['throughput'])} | {entry['verdict']} |"
                )
    lines.append("")
    lines.append("PASS (no ratio beyond its limit)" if release["ok"] else "FAIL:")
    lines.extend(f"- {failure}" for failure in release["failures"])
    if release["unproven"]:
        lines.append("")
        lines.append("Inside the limit but not proven by this run's sample size:")
        lines.extend(f"- {note}" for note in release["unproven"])
    lines.append("")
    return lines


def render_economics_section(economics: dict) -> list[str]:
    lines = [
        "## Compute economics (pooled over the ladder)",
        "",
        "Cost per accepted answer = everything the mode spent (failed and "
        "unverifiable requests included) divided by the answers the "
        "deterministic checkers accepted. Engine time counts only the rows "
        "whose engine reported timings.",
        "",
        "| mode | accepted / judged | calls | calls per accepted | vs off "
        "| completion tok per accepted | engine ms per accepted (rows) "
        "| escalated | extra calls | extra calls per rescue |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for mode in MODES:
        entry = economics.get(mode, {})
        engine = (
            f"{_text(entry.get('engine_ms_per_accepted'))} ({entry.get('engine_ms_rows')})"
            if entry.get("engine_ms_per_accepted") is not None
            else f"n/a ({entry.get('engine_ms_rows')})"
        )
        lines.append(
            f"| {mode} | {entry.get('accepted')} / {entry.get('judged')} "
            f"| {entry.get('calls_total')} | {_text(entry.get('calls_per_accepted'), 2)} "
            f"| {_text(entry.get('calls_per_accepted_ratio_vs_off'), 3)} "
            f"| {_text(entry.get('completion_tokens_per_accepted'), 1)} | {engine} "
            f"| {entry.get('escalated')} | {entry.get('extra_calls')} "
            f"| {_text(entry.get('extra_calls_per_rescue'), 2)} |"
        )
    lines.append("")
    return lines


def render_recovery_section(recovery: dict) -> list[str]:
    lines = [
        "## Recovery-eligible pairs (where off failed)",
        "",
        f"Eligible pairs: {recovery['eligible_pairs']}. Recovery claim: {recovery['claim']}.",
        "",
        "| mode | wins | losses | unanswered | exact sign-test p | supported "
        "| extra calls per win |",
        "|---|---|---|---|---|---|---|",
    ]
    for mode, entry in recovery["modes"].items():
        lines.append(
            f"| {mode} | {entry['wins']} | {entry['losses']} | {entry['unanswered']} "
            f"| {entry['p_value']:.4f} | {entry['supported']} "
            f"| {_text(entry['extra_calls_per_win'], 2)} |"
        )
    lines.append("")
    return lines


def render_admission_section(admission: dict) -> list[str]:
    lines = [
        "## Admission verdicts, stage ledger and acceptance cross-check",
        "",
        "Buffered requests only (a passing stream carries no ledger). The "
        "cross-check compares the lane's own `accepted=` with the "
        "independent checker.",
        "",
    ]
    for mode in MODES:
        entry = admission.get(mode, {})
        verdicts = entry.get("admission_verdicts") or {}
        verdict_text = (
            ", ".join(f"{label} {count}" for label, count in verdicts.items()) or "none"
        )
        lines.append(
            f"**{mode}** - admission verdicts: {verdict_text}; engine time "
            f"{_text(entry.get('engine_ms_mean'))} ms mean over "
            f"{entry.get('engine_ms_rows')} rows; accepted cross-check on "
            f"{entry['accepted_crosscheck']['rows']} rows: "
            f"{entry['accepted_crosscheck']['lane_accepted_checker_failed']} accepted "
            "by the lane but failed by the checker, "
            f"{entry['accepted_crosscheck']['lane_rejected_checker_passed']} rejected "
            "by the lane but passed by the checker."
        )
        lines.append("")
        stages = entry.get("stages") or {}
        if stages:
            lines.append(
                "| stage | rows | wall ms mean | prompt tok mean | completion tok mean |"
            )
            lines.append("|---|---|---|---|---|")
            for name, stage in stages.items():
                lines.append(
                    f"| {name} | {stage['rows']} | {_text(stage['wall_ms_mean'])} "
                    f"| {_text(stage['prompt_tokens_mean'])} "
                    f"| {_text(stage['completion_tokens_mean'])} |"
                )
            lines.append("")
    return lines


def render_reliability_section(reliability: dict) -> list[str]:
    lines = [
        "## Reliability (transport and gateway errors, not answer quality)",
        "",
        "| mode | requests | errors | error rate | pin mismatches | verdict |",
        "|---|---|---|---|---|---|",
    ]
    for mode in MODES:
        entry = reliability[mode]
        lines.append(
            f"| {mode} | {entry['requests']} | {entry['errors']} "
            f"| {entry['error_rate']} | {entry['pin_mismatches']} | {entry['verdict']} |"
        )
    lines.append("")
    return lines


def render_stats_section(stats: dict | None) -> list[str]:
    if not stats or not stats.get("delta"):
        return []
    lines = [
        "## Server-side accounting (GET /api/adaptive/stats, lane lifetime counters)",
        "",
        "The lanes are not keyed by mode, so the delta covers auto and deep "
        "together; a pair missing from the before-snapshot reports its whole "
        "lifetime. Cross-check: the run delta of `calls` should match the "
        "receipts' call total of the adaptive rows.",
        "",
        "| pair | since | calls | accepted | prompt tok | completion tok | engine ms "
        "| lifetime calls per accepted |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for pair, entry in sorted(stats["delta"].items()):
        counters = entry["counters"]
        lifetime = entry.get("lifetime_cost_per_accepted_answer") or {}
        lines.append(
            f"| {pair} | {entry['since']} | {counters.get('calls', 'n/a')} "
            f"| {counters.get('accepted', 'n/a')} | {counters.get('prompt_tokens', 'n/a')} "
            f"| {counters.get('completion_tokens', 'n/a')} | {counters.get('engine_ms', 'n/a')} "
            f"| {_text(lifetime.get('calls'), 2)} |"
        )
    lines.append("")
    return lines


def write_outputs(out_dir: Path, report: dict, rows: list[dict]) -> None:
    """Write JSON, JSONL, CSV and Markdown artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "adaptive-report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    with (out_dir / "rows.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    summaries = report["summaries"]
    with (out_dir / "summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["concurrency", "mode", "case", *CSV_COLUMNS])
        for key in sorted(
            summaries, key=lambda item: (int(item.split("|", 1)[0][1:]), item)
        ):
            _, mode, case = key.split("|", 2)
            writer.writerow(
                [key.split("|", 1)[0][1:], mode, case]
                + [summaries[key].get(name) for name in CSV_COLUMNS]
            )
    (out_dir / "report.md").write_text(render_markdown(report))


def load_rows(rows_dir: Path, receipt: dict) -> list[dict]:
    """Load a finished run's rows for re-judging, restoring the level of each
    row when the run predates the per-row concurrency field and the wire
    format when it predates that too."""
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
    for row in rows:
        row.setdefault("request_mode", receipt.get("request_mode", "stream"))
        if "receipt_fields" not in row:
            row["receipt_fields"] = parse_receipt(row.get("receipt"))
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


def _summaries_by_key(summaries: dict[tuple[str, str, int], dict]) -> dict[str, dict]:
    return {
        f"c{concurrency}|{mode}|{case}": summary
        for (mode, case, concurrency), summary in sorted(
            summaries.items(), key=lambda item: (item[0][2], item[0])
        )
    }


def judge(rows: list[dict], receipt: dict, walls: dict[int, float], seed: int) -> dict:
    """Re-judge a run's rows under the current harness: every gate, the
    economics, the per-case summaries and the charts."""
    report = build_report(rows, receipt, walls, seed)
    report["summaries"] = _summaries_by_key(summarise_by_level(rows))
    try:
        import bench_charts

        report["charts"] = bench_charts.render_adaptive_charts(
            report, Path(receipt["output_dir"])
        )
    except ImportError:
        report["charts"] = []
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Adaptive inference A/B harness: off vs auto vs deep, streaming or buffered"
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
        "--no-stream",
        action="store_true",
        help="send buffered requests: the whole ladder, the admission verdict "
        "and the stage ledger run; TTFT is not measured",
    )
    parser.add_argument(
        "--timeout-secs",
        type=float,
        default=REQUEST_TIMEOUT_SECS,
        help="per-request timeout (deep consensus can run long)",
    )
    parser.add_argument(
        "--no-charts",
        action="store_true",
        help="skip the SVG charts",
    )
    parser.add_argument(
        "--from-rows",
        help="re-judge a finished run: directory holding rows.jsonl "
        "and adaptive-report.json; no request is sent",
    )
    parser.add_argument(
        "--reuse-from",
        help="directory of finished runs (DIR/*/adaptive-report.json): a run "
        "with the same run key is re-judged instead of measured",
    )
    args = parser.parse_args(argv)
    out_dir = Path(args.output)
    request_mode = "buffered" if args.no_stream else "stream"
    reused_from = None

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
    else:
        if not args.base_url or not args.model:
            parser.error(
                "--base-url and --model are required unless --from-rows is given"
            )
        base_url = args.base_url.rstrip("/")
        cases = build_cases()
        if args.decompose_tasks:
            cases.append(build_decompose_case())
        ladder = [int(level) for level in args.concurrency.split(",") if level.strip()]
        key = run_key(
            {
                "harness_version": HARNESS_VERSION,
                "model": args.model,
                "blazar_version": server_version(base_url),
                "cases": [case["name"] for case in cases],
                "runs": args.runs,
                "warmup": args.warmup,
                "seed": args.seed,
                "concurrency_ladder": ladder,
                "request_mode": request_mode,
            }
        )
        print(f"run key {key} ({request_mode}, {args.model})")
        rows_dir = (
            find_reusable(Path(args.reuse_from), key) if args.reuse_from else None
        )
        if rows_dir is not None:
            print(f"reusing {rows_dir}: same run key, no request is sent")
            reused_from = str(rows_dir)
            old_report = json.loads((rows_dir / "adaptive-report.json").read_text())
            rows = load_rows(rows_dir, old_report["receipt"])
            walls = {
                int(level): float(wall)
                for level, wall in old_report["wall_secs_by_concurrency"].items()
            }
            receipt = dict(old_report["receipt"])
        else:
            rng = random.Random(args.seed)
            for case in cases:
                for mode in MODES:
                    for _ in range(args.warmup):
                        run_one(
                            base_url,
                            args.model,
                            case,
                            mode,
                            -1,
                            stream=not args.no_stream,
                            timeout=args.timeout_secs,
                        )
            stats_before = fetch_stats(base_url)
            rows = []
            walls = {}
            for concurrency in ladder:
                level_rows, wall = run_matrix(
                    base_url,
                    args.model,
                    cases,
                    args.runs,
                    concurrency,
                    rng,
                    stream=not args.no_stream,
                    timeout=args.timeout_secs,
                )
                rows.extend(level_rows)
                walls[concurrency] = wall
            stats_after = fetch_stats(base_url)
            receipt = {
                "run_key": key,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "harness_version": HARNESS_VERSION,
                "blazar_version": server_version(base_url),
                "base_url": base_url,
                "model": args.model,
                "request_mode": request_mode,
                "runs": args.runs,
                "warmup": args.warmup,
                "seed": args.seed,
                "concurrency_ladder": ladder,
                "cases": [case["name"] for case in cases],
                "modes": list(MODES),
                "release_gate_thresholds": dict(RELEASE_LIMITS),
                "python": sys.version.split()[0],
            }
    receipt["output_dir"] = str(out_dir)
    report = judge(rows, receipt, walls, args.seed)
    if reused_from is not None:
        report["receipt"]["reused_from"] = reused_from
        report["receipt"]["rejudged_harness_version"] = HARNESS_VERSION
    if args.no_charts:
        report["charts"] = []
    if not args.from_rows and reused_from is None:
        report["server_stats"] = {
            "available": stats_after is not None,
            "delta": stats_delta(stats_before, stats_after),
        }

    write_outputs(out_dir, report, rows)
    print(f"wrote {out_dir}/adaptive-report.json, rows.jsonl, summary.csv, report.md")
    pin_mismatches = sum(
        report["reliability"][mode]["pin_mismatches"] for mode in MODES
    )
    release = report["release_gates"]
    if report["quality_gate"]["ok"]:
        print("quality gate: PASS (no significant paired loss, no extra non-answers)")
    else:
        print("quality gate: FAIL")
        for failure in report["quality_gate"]["failures"]:
            print(f"  - {failure}")
    if release["ok"]:
        print(
            f"release gates: PASS ({len(release['unproven'])} ratio(s) inside the limit but unproven)"
        )
    else:
        print("release gates: FAIL")
        for failure in release["failures"]:
            print(f"  - {failure}")
    if pin_mismatches:
        print(
            f"integrity: FAIL ({pin_mismatches} receipt(s) named another mode than the pin)"
        )
    recovery = report["recovery"]
    print(f"recovery: {recovery['claim']}")
    if report["quality_gate"]["ok"] and release["ok"] and not pin_mismatches:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
