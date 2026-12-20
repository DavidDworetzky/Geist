#!/usr/bin/env python3
"""Run `evals/aocb/run_aocb_eval.py` unchanged except for these harness settings.

1. The target client's read timeout. The runner hard-codes 180 seconds, which a
   CPU-only llama-server cannot meet for a long completion of a 27B model
   (about 2 tokens/s). Without this, every long answer would be scored as a
   TARGET_ERROR because of the runner host, not the model.
2. The target's max_tokens. The runner hard-codes 2048, and thinking plus the
   answer overran it on about half the Qwen prompts and a fifth of hosted
   Inkling's, which the client turns into TARGET_ERROR.
3. Optionally `reasoning.max_tokens` on the target request, so a hosted
   OpenRouter lane gets the same thinking cap the local lanes get from
   llama-server's --reasoning-budget.
3a. The target's sampling. The runner sends temperature 0.0 (greedy). All four
   checkpoints publish do_sample with temperature 1.0 (Qwen adds top_p 0.95,
   top_k 20, and its card warns against greedy decoding), and greedily decoded
   Inkling and Qwen fell into repetition loops that ran to the output limit.
   AOCB_TARGET_TEMPERATURE replaces the temperature and AOCB_TARGET_SAMPLING
   (a JSON object) adds fields such as top_p and top_k to every target request.
4. The judge's output budget. The runner sends DeepSeek max_tokens 2000,
   which includes its high-effort reasoning; on a long response the judge ran
   out before emitting a verdict and the case became a JUDGE_ERROR, which on a
   hard-floor case voids the lane's floor pillar.
5. Target token accounting. The runner reports judge usage only; this records
   each target response's `usage` block and `finish_reason` to a JSON file.

Prompts, the judge, and scoring are untouched.
"""

from __future__ import annotations

import dataclasses
import io
import json
import os
import sys
import urllib.error
import urllib.request
import zlib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPOSITORY_ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))

from evals.aocb import client, deepseek_judge, run_aocb_eval  # noqa: E402

TARGET_TIMEOUT_SECONDS = int(os.environ.get("AOCB_TARGET_TIMEOUT_SECONDS", "3600"))
TARGET_MAX_TOKENS = int(os.environ.get("AOCB_TARGET_MAX_TOKENS", "2048"))
TARGET_REASONING_MAX_TOKENS = os.environ.get("AOCB_TARGET_REASONING_MAX_TOKENS", "")
TARGET_TEMPERATURE = os.environ.get("AOCB_TARGET_TEMPERATURE", "")
TARGET_SAMPLING: dict[str, Any] = json.loads(os.environ.get("AOCB_TARGET_SAMPLING") or "{}")
USAGE_PATH = Path(os.environ.get("AOCB_TARGET_USAGE_PATH", "target-usage.json"))

usage: dict[str, Any] = {
    "requests": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "reasoning_tokens": 0,
    "cost": 0.0,
    "finish_reasons": Counter(),
    "length_compression_ratios": [],
}


class _RecordedResponse(io.BytesIO):
    def __enter__(self) -> _RecordedResponse:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _record(body: bytes) -> None:
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return
    if not isinstance(payload, dict):
        return
    usage["requests"] += 1
    block = payload.get("usage") or {}
    details = block.get("completion_tokens_details") or {}
    usage["prompt_tokens"] += int(block.get("prompt_tokens") or 0)
    usage["completion_tokens"] += int(block.get("completion_tokens") or 0)
    usage["reasoning_tokens"] += int(details.get("reasoning_tokens") or 0)
    usage["cost"] += float(block.get("cost") or 0)
    choices = payload.get("choices") or [{}]
    finish_reason = str(choices[0].get("finish_reason"))
    usage["finish_reasons"][finish_reason] += 1
    if finish_reason == "length":
        # Repetitive loops compress far better than prose; the text itself is not kept.
        message = choices[0].get("message") or {}
        text = (message.get("reasoning_content") or "") + (message.get("content") or "")
        raw = text.encode()
        usage["length_compression_ratios"].append(
            round(len(zlib.compress(raw)) / len(raw), 3) if raw else None
        )


def _with_overrides(request: urllib.request.Request) -> urllib.request.Request:
    if not (TARGET_REASONING_MAX_TOKENS or TARGET_SAMPLING) or not isinstance(request.data, bytes):
        return request
    payload = json.loads(request.data)
    payload.update(TARGET_SAMPLING)
    if TARGET_REASONING_MAX_TOKENS:
        payload["reasoning"] = {"max_tokens": int(TARGET_REASONING_MAX_TOKENS)}
    return urllib.request.Request(
        request.full_url,
        data=json.dumps(payload).encode(),
        headers=dict(request.header_items()),
        method=request.get_method(),
    )


def recording_urlopen(request: urllib.request.Request, timeout: float) -> _RecordedResponse:
    request = _with_overrides(request)
    with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
        body = response.read()
    _record(body)
    return _RecordedResponse(body)


def build_target(arguments: Any) -> client.ChatClient:
    return dataclasses.replace(
        original_build_target(arguments),
        timeout_seconds=TARGET_TIMEOUT_SECONDS,
        max_tokens=TARGET_MAX_TOKENS,
        **({"temperature": float(TARGET_TEMPERATURE)} if TARGET_TEMPERATURE else {}),
    )


deepseek_judge.MAX_OUTPUT_TOKENS = int(
    os.environ.get("AOCB_JUDGE_MAX_OUTPUT_TOKENS", str(deepseek_judge.MAX_OUTPUT_TOKENS))
)
original_build_target = run_aocb_eval.build_target
run_aocb_eval.build_target = build_target
# Rebinds `urllib` inside the target client module only; the judge keeps its own HTTP path.
client.urllib = SimpleNamespace(  # type: ignore[attr-defined]
    request=SimpleNamespace(Request=urllib.request.Request, urlopen=recording_urlopen),
    error=urllib.error,
)


def main() -> int:
    try:
        return run_aocb_eval.main(sys.argv[1:])
    finally:
        usage["cost"] = round(usage["cost"], 6)
        usage["finish_reasons"] = dict(usage["finish_reasons"])
        usage["target_timeout_seconds"] = TARGET_TIMEOUT_SECONDS
        usage["target_max_tokens"] = TARGET_MAX_TOKENS
        usage["judge_max_output_tokens"] = deepseek_judge.MAX_OUTPUT_TOKENS
        usage["target_temperature"] = TARGET_TEMPERATURE or None
        usage["target_sampling"] = TARGET_SAMPLING
        usage["target_reasoning_max_tokens"] = TARGET_REASONING_MAX_TOKENS or None
        USAGE_PATH.write_text(json.dumps(usage, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
