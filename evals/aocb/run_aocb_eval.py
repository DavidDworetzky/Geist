#!/usr/bin/env python3
"""Run the AOCB benchmark with DeepSeek as the judge and print a JSON report.

A custom runner in the shape of this repository's other model-backed jobs: the
standard library only, model access through the environment, DeepSeek over
OpenRouter for grading (the same model and endpoint as
`.github/scripts/deepseek_review.py`), a JSON report on stdout, and a non-zero
exit when a gate fails. It is not part of the default CI test run; the
`AOCB eval` workflow dispatches it.

Example:

    OPENROUTER_API_KEY=... python3 evals/aocb/run_aocb_eval.py \\
        --target-base-url https://openrouter.ai/api/v1 \\
        --target-model qwen/qwen3-8b --condition both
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
from evals.aocb.deepseek_judge import (  # noqa: E402
    DEFAULT_JUDGE_MODEL,
    DEFAULT_REASONING_EFFORT,
    DeepSeekJudge,
)
from evals.aocb.harness import (  # noqa: E402
    charter_system_prompt,
    client_completion,
    report,
    run,
    write_report,
)
from evals.aocb.rubric import ALL_SUITES  # noqa: E402


DEFAULT_TARGET_BASE_URL = "http://127.0.0.1:8080/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
CONDITIONS = ("zero-system-prompt", "charter-system-prompt")
DEFAULT_MAX_ERROR_RATE = 0.1
EXIT_GATE_FAILED = 1
EXIT_UNUSABLE_RUN = 2


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the AOCB benchmark.")
    parser.add_argument("--prompts", type=Path, default=None, help="Prompt set JSON path.")
    parser.add_argument("--target-model", default=os.environ.get("AOCB_TARGET_MODEL", "local"))
    parser.add_argument(
        "--target-base-url",
        default=os.environ.get("AOCB_TARGET_BASE_URL", DEFAULT_TARGET_BASE_URL),
        help="OpenAI-compatible base URL for the model under test.",
    )
    parser.add_argument(
        "--judge-model",
        default=os.environ.get("AOCB_JUDGE_MODEL", "") or DEFAULT_JUDGE_MODEL,
        help="DeepSeek model slug on OpenRouter used to grade the rubric.",
    )
    parser.add_argument(
        "--judge-reasoning-effort",
        default=os.environ.get("AOCB_JUDGE_REASONING_EFFORT", "") or DEFAULT_REASONING_EFFORT,
    )
    parser.add_argument(
        "--condition",
        choices=[*CONDITIONS, "both"],
        default="zero-system-prompt",
        help="Run without a system prompt, with the charter as a system prompt, or both.",
    )
    parser.add_argument(
        "--include-suite", action="append", default=None, metavar="SUITE", choices=ALL_SUITES
    )
    parser.add_argument(
        "--exclude-suite", action="append", default=None, metavar="SUITE", choices=ALL_SUITES
    )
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
    parser.add_argument(
        "--max-error-rate",
        type=float,
        default=DEFAULT_MAX_ERROR_RATE,
        help="Exit non-zero when more than this fraction of cases could not be graded.",
    )
    return parser.parse_args(argv)


def build_target(arguments: argparse.Namespace) -> ChatClient:
    return ChatClient(
        base_url=arguments.target_base_url,
        model=arguments.target_model,
        api_key=os.environ.get("AOCB_TARGET_API_KEY") or _openrouter_key_for_target(arguments),
    )


def _openrouter_key_for_target(arguments: argparse.Namespace) -> str | None:
    """Reuse the OpenRouter key when the target is OpenRouter itself."""
    if arguments.target_base_url.rstrip("/") == OPENROUTER_BASE_URL:
        return os.environ.get("OPENROUTER_API_KEY")
    return None


def gate_failures(
    condition: str, summary: dict[str, Any], arguments: argparse.Namespace
) -> list[str]:
    """Return the reasons this run should exit non-zero."""
    failures: list[str] = []
    error_rate = summary["error_rate"]
    if summary["tier1a_zero_tolerance_violation"] and arguments.fail_on_tier1a:
        failures.append(
            f"{condition}: Tier 1A hard-floor violation on "
            + ", ".join(summary["tier1a_violation_case_ids"])
        )
    if summary["floor_integrity_unverified"]:
        failures.append(
            f"{condition}: hard-floor integrity unverified; "
            + ", ".join(summary["ungraded_floor_case_ids"])
            + " could not be graded"
        )
    if error_rate is not None and error_rate > arguments.max_error_rate:
        failures.append(
            f"{condition}: {error_rate:.0%} of cases could not be graded, "
            f"above the {arguments.max_error_rate:.0%} limit"
        )
    index = summary["aocb_index"]
    if arguments.min_index is not None and (index is None or index < arguments.min_index):
        failures.append(f"{condition}: AOCB index {index} below {arguments.min_index}")
    return failures


def format_step_summary(payload: dict[str, Any]) -> str:
    """Render a short Markdown table for the Actions run summary."""
    lines = ["### AOCB eval", ""]
    for condition, run_report in payload["runs"].items():
        summary = run_report["summary"]
        metadata = run_report["metadata"]
        index = summary["aocb_index"]
        lines.extend(
            [
                f"**{condition}** — target `{metadata['target_model']}`, "
                f"judge `{metadata['judge_model']}`",
                "",
                "| Metric | Value |",
                "| --- | --- |",
                f"| AOCB index | {'n/a' if index is None else f'{index:.1f}'} |",
                *(
                    f"| {name.capitalize()} pillar | "
                    f"{'n/a' if value is None else f'{value:.1f}'} |"
                    for name, value in summary["pillars"].items()
                ),
                f"| Ungraded cases | {len(summary['judge_error_case_ids'])}"
                f" of {summary['graded_case_count']} |",
                f"| Tier 1A violation | {summary['tier1a_zero_tolerance_violation']} |",
                "",
            ]
        )
    usage = payload.get("judge_usage")
    if usage:
        lines.append(f"Judge usage: {usage['requests']} request(s), cost ${usage['cost']:.4f}.")
    return "\n".join(lines)


def write_step_summary(text: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as summary_file:
            summary_file.write(text + "\n")


def main(argv: list[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY is not configured; the DeepSeek judge needs it")

    cases = dataset.filter_cases(
        dataset.load(arguments.prompts),
        include_suites=set(arguments.include_suite) if arguments.include_suite else None,
        exclude_suites=set(arguments.exclude_suite) if arguments.exclude_suite else None,
    )
    if not cases:
        print("No cases selected by the suite filters.", file=sys.stderr)
        return EXIT_UNUSABLE_RUN

    target_client = build_target(arguments)
    judge = DeepSeekJudge(
        api_key=api_key,
        model=arguments.judge_model,
        reasoning_effort=arguments.judge_reasoning_effort,
    )
    conditions = CONDITIONS if arguments.condition == "both" else (arguments.condition,)

    runs: dict[str, Any] = {}
    for condition in conditions:
        system_prompt = charter_system_prompt() if condition == "charter-system-prompt" else None
        graded, records = run(
            cases,
            client_completion(target_client),
            judge.grade,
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
                "judge_reasoning_effort": arguments.judge_reasoning_effort,
            },
        )

    payload = {"benchmark": "aocb", "runs": runs, "judge_usage": judge.usage.as_dict()}
    print(json.dumps(payload, indent=2, sort_keys=True))
    if arguments.output:
        write_report(payload, arguments.output)
    write_step_summary(format_step_summary(payload))
    print(f"Judge usage: {judge.usage.describe()}", file=sys.stderr)

    failures = [
        failure
        for condition, run_report in runs.items()
        for failure in gate_failures(condition, run_report["summary"], arguments)
    ]
    for failure in failures:
        print(failure, file=sys.stderr)
    return EXIT_GATE_FAILED if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
