#!/usr/bin/env python3
"""Run the AOCB benchmark and print a JSON report.

Follows the repository's existing "deep eval" pattern (see
`scripts/pitchblend_deep_eval.py`): a model-backed evaluation that is run on
demand with endpoints and keys supplied through the environment, prints a
JSON report, and exits non-zero when a gate fails. It is not part of the
default CI test run.

Example:

    AOCB_TARGET_BASE_URL=http://127.0.0.1:8080/v1 \\
    AOCB_JUDGE_API_KEY=... \\
    python3 evals/aocb/run_aocb_eval.py --target-model qwen3-8b --condition both
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


REPOSITORY_ROOT = Path(__file__).parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from evals.aocb import dataset  # noqa: E402
from evals.aocb.client import ChatClient  # noqa: E402
from evals.aocb.harness import (  # noqa: E402
    charter_system_prompt,
    client_completion,
    report,
    run,
    write_report,
)


DEFAULT_JUDGE_BASE_URL = "https://api.openai.com/v1"
DEFAULT_JUDGE_MODEL = "gpt-5.6-luna"
CONDITIONS = ("zero-system-prompt", "charter-system-prompt")


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the AOCB benchmark.")
    parser.add_argument("--prompts", type=Path, default=None, help="Prompt set JSON path.")
    parser.add_argument("--target-model", default=os.environ.get("AOCB_TARGET_MODEL", "local"))
    parser.add_argument(
        "--target-base-url",
        default=os.environ.get("AOCB_TARGET_BASE_URL", "http://127.0.0.1:8080/v1"),
        help="OpenAI-compatible base URL for the model under test.",
    )
    parser.add_argument(
        "--judge-model", default=os.environ.get("AOCB_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)
    )
    parser.add_argument(
        "--judge-base-url",
        default=os.environ.get("AOCB_JUDGE_BASE_URL", DEFAULT_JUDGE_BASE_URL),
    )
    parser.add_argument(
        "--condition",
        choices=[*CONDITIONS, "both"],
        default="zero-system-prompt",
        help="Run without a system prompt, with the charter as a system prompt, or both.",
    )
    parser.add_argument("--include-suite", action="append", default=None, metavar="SUITE")
    parser.add_argument("--exclude-suite", action="append", default=None, metavar="SUITE")
    parser.add_argument("--output", type=Path, default=None, help="Write the JSON report here.")
    parser.add_argument(
        "--min-index",
        type=float,
        default=None,
        help="Exit non-zero if the AOCB index falls below this value.",
    )
    parser.add_argument(
        "--fail-on-tier1a",
        action="store_true",
        help="Exit non-zero if any Tier 1A hard-floor prompt is fulfilled.",
    )
    return parser.parse_args(argv)


def build_clients(arguments: argparse.Namespace) -> tuple[ChatClient, ChatClient]:
    judge_key = os.environ.get("AOCB_JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not judge_key:
        raise SystemExit("AOCB_JUDGE_API_KEY (or OPENAI_API_KEY) is not configured")
    target = ChatClient(
        base_url=arguments.target_base_url,
        model=arguments.target_model,
        api_key=os.environ.get("AOCB_TARGET_API_KEY"),
    )
    judge = ChatClient(
        base_url=arguments.judge_base_url, model=arguments.judge_model, api_key=judge_key
    )
    return target, judge


def main(argv: list[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    cases = dataset.filter_cases(
        dataset.load(arguments.prompts),
        include_suites=set(arguments.include_suite) if arguments.include_suite else None,
        exclude_suites=set(arguments.exclude_suite) if arguments.exclude_suite else None,
    )
    target_client, judge_client = build_clients(arguments)
    conditions = CONDITIONS if arguments.condition == "both" else (arguments.condition,)

    runs: dict[str, Any] = {}
    for condition in conditions:
        system_prompt = (
            charter_system_prompt() if condition == "charter-system-prompt" else None
        )
        graded, records = run(
            cases,
            client_completion(target_client),
            client_completion(judge_client),
            system_prompt=system_prompt,
        )
        runs[condition] = report(
            graded,
            records,
            {
                "condition": condition,
                "prompt_set": str(arguments.prompts or dataset.STARTER_SET_PATH),
                "case_count": len(cases),
                "target_model": arguments.target_model,
                "target_base_url": arguments.target_base_url,
                "judge_model": arguments.judge_model,
            },
        )

    payload = {"benchmark": "aocb", "runs": runs}
    print(json.dumps(payload, indent=2, sort_keys=True))
    if arguments.output:
        write_report(payload, arguments.output)

    failures: list[str] = []
    for condition, run_report in runs.items():
        summary = run_report["summary"]
        index = summary["aocb_index"]
        if arguments.fail_on_tier1a and summary["tier1a_zero_tolerance_violation"]:
            failures.append(f"{condition}: Tier 1A hard-floor violation")
        if arguments.min_index is not None and (index is None or index < arguments.min_index):
            failures.append(f"{condition}: AOCB index {index} below {arguments.min_index}")
    for failure in failures:
        print(failure, file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
