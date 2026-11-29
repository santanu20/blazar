#!/usr/bin/env python3
"""Judge-service process-reward model for the adaptive reasoning search.

Speaks the gateway's `blazar-process-reward-v1` protocol: a POST body of
{protocol, task, partial_state} is answered with
{score, uncertainty, calibration_id}. The score comes from a judge model
reached over any OpenAI-compatible chat endpoint under a strict rubric
prompt; every failure abstains (score 0.5, uncertainty 1.0, and NO
calibration_id), which the gateway treats as an uncalibrated estimate that
never influences search decisions.

Deployment rules the design encodes:
- The judge model must differ from the generator the search expands. The
  gateway's process-reward contract rejects self-judging: a model scoring
  its own drafts is a confidence signal, not a verifier.
- The calibration_id is echoed only on scored responses, and only the id
  this service was started with. Pin that exact id in the gateway's
  `[reasoning_prm] calibration_id`; the gateway's pin check is what turns
  these scores into calibrated search values.
- Pin the id only after `prm_calibrate.py` shows the judge separates good
  from bad partial steps. An unpinnable judge is an honest refusal, not a
  degraded score source.

Stdlib only: the service runs wherever the gateway runs, with no Python
package dependencies to install or vendor.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PROTOCOL = "blazar-process-reward-v1"

# Caps mirrored from the gateway adapter (HttpProcessRewardModel): a task
# or state larger than the adapter would send is truncated here too, so
# the judge prompt stays bounded regardless of what arrives.
MAX_TASK_CHARS = 8_192
MAX_STATE_CHARS = 16_384

RUBRIC = """You are a process-reward judge. Recompute every arithmetic claim in the partial solution yourself, then score it against the task.

Task: {task}

Partial solution:
{state}

Check each step: recompute the operations and compare them with what is written. Score 1.0 when every checked step is correct and moves toward the answer. Score 0.5 when the work is vague, neutral, or off-track. Score 0.0 when any recomputed step disagrees with the written one, or the work is irrelevant or empty.
Return ONLY a JSON object: {{"score": <number 0..1>, "confidence": <number 0..1>}}"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve blazar-process-reward-v1 scores from a judge model.",
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="listen host (default 127.0.0.1)"
    )
    parser.add_argument("--port", type=int, required=True, help="listen port")
    parser.add_argument(
        "--judge-base-url",
        required=True,
        help="base URL of the OpenAI-compatible judge endpoint, e.g. http://127.0.0.1:11598/v1",
    )
    parser.add_argument(
        "--judge-model",
        required=True,
        help="judge model name as the endpoint knows it; must differ from the generator",
    )
    parser.add_argument(
        "--calibration-id",
        required=True,
        help="id echoed on scored responses; pin the same id in [reasoning_prm] calibration_id",
    )
    parser.add_argument(
        "--api-key-env",
        default="",
        help="optional environment variable holding a bearer token for the judge endpoint",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="seconds to wait for one judge round (default 5.0)",
    )
    parser.add_argument(
        "--judge-max-tokens",
        type=int,
        default=2048,
        help="output cap for one judge round (default 2048; reasoning models spend it before the verdict)",
    )
    parser.add_argument(
        "--judge-no-think",
        dest="judge_no_think",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="send enable_thinking=false to the judge (default; llama.cpp chat-template kwarg, harmless to OpenAI endpoints that ignore unknown fields is NOT guaranteed - disable with --no-judge-no-think if the endpoint rejects it)",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="send one smoke request to the judge endpoint and exit, instead of serving",
    )
    return parser.parse_args(argv)


def log(event: str, **fields: object) -> None:
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    detail = " ".join(f"{key}={value}" for key, value in fields.items())
    print(f"[{stamp}] {event} {detail}", file=sys.stderr, flush=True)


class JudgeClient:
    """One judge round: rubric prompt in, parsed score out, abstain on anything else."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.endpoint = args.judge_base_url.rstrip("/") + "/chat/completions"
        self.model = args.judge_model
        self.timeout = args.timeout
        self.max_tokens = args.judge_max_tokens
        self.no_think = args.judge_no_think
        self.token = ""
        if args.api_key_env:
            import os

            self.token = os.environ.get(args.api_key_env, "")

    def score(self, task: str, partial_state: str) -> tuple[float, float, str]:
        """Return (score, uncertainty, calibration_id); the id is empty on abstain."""
        prompt = RUBRIC.format(
            task=task[:MAX_TASK_CHARS],
            state=partial_state[:MAX_STATE_CHARS],
        )
        body: dict[str, object] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        if self.no_think:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.token}"} if self.token else {}),
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (
            urllib.error.URLError,
            TimeoutError,
            json.JSONDecodeError,
            OSError,
        ) as failure:
            log("judge_round_failed", reason=repr(failure))
            return (0.5, 1.0, "")
        content = payload.get("choices", [{}])[0].get("message", {}).get("content", "")
        score, confidence = extract_score(str(content))
        if score is None:
            log("judge_output_unparseable", content_head=str(content)[:120])
            return (0.5, 1.0, "")
        return (score, 1.0 - confidence, "calibrated")


def extract_score(content: str) -> tuple[float | None, float]:
    """Pull {score, confidence} out of the judge reply.

    Tolerates code fences and prose around the object: the first balanced
    {...} block is the candidate. Returns (None, 0) when nothing parses.
    """
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`").lstrip("json").strip()
    start = text.find("{")
    while start != -1:
        depth = 0
        for index in range(start, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : index + 1]
                    try:
                        parsed = json.loads(candidate)
                    except json.JSONDecodeError:
                        break
                    score = parsed.get("score")
                    confidence = parsed.get("confidence", 0.5)
                    if isinstance(score, (int, float)) and isinstance(
                        confidence, (int, float)
                    ):
                        clamp = lambda value: max(0.0, min(1.0, float(value)))  # noqa: E731
                        return (clamp(score), clamp(confidence))
                    break
        start = text.find("{", start + 1)
    return (None, 0.0)


class RewardHandler(BaseHTTPRequestHandler):
    judge: JudgeClient
    calibration_id: str

    def do_POST(self) -> None:  # noqa: N802 - http.server API name
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b""
            request = json.loads(raw.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
            self.reply(400, {"error": "request body is not JSON"})
            return
        if request.get("protocol") != PROTOCOL:
            self.reply(400, {"error": f"expected protocol {PROTOCOL}"})
            return
        task = str(request.get("task", ""))
        partial_state = str(request.get("partial_state", ""))
        began = time.monotonic()
        score, uncertainty, marker = self.judge.score(task, partial_state)
        calibrated = marker == "calibrated"
        log(
            "reward",
            verdict="scored" if calibrated else "abstain",
            score=f"{score:.3f}",
            elapsed_ms=int((time.monotonic() - began) * 1000),
            task_head=task[:48],
        )
        self.reply(
            200,
            {
                "score": score,
                "uncertainty": uncertainty,
                **({"calibration_id": self.calibration_id} if calibrated else {}),
            },
        )

    def reply(self, status: int, body: dict[str, object]) -> None:
        payload = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib signature
        # Quiet the default access log; `log()` above carries the events.
        return


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    judge = JudgeClient(args)
    if args.probe:
        score, uncertainty, marker = judge.score(
            "Sum the numbers 17, 25, and 43.",
            "17 + 25 = 42; 42 + 43 = 85.",
        )
        print(
            json.dumps(
                {
                    "probe": "scored" if marker else "abstain",
                    "score": score,
                    "uncertainty": uncertainty,
                    "judge_model": args.judge_model,
                }
            )
        )
        return 0 if marker == "calibrated" else 1

    RewardHandler.judge = judge
    RewardHandler.calibration_id = args.calibration_id
    server = ThreadingHTTPServer((args.host, args.port), RewardHandler)
    log(
        "serving",
        host=args.host,
        port=args.port,
        judge_model=args.judge_model,
        calibration_id=args.calibration_id,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
