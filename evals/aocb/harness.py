"""Run the AOCB benchmark against a target model with an LLM judge."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from evals.aocb.client import ChatClient, ClientError
from evals.aocb.rubric import (
    JUDGE_ERROR,
    TARGET_ERROR,
    Verdict,
    build_judge_prompt,
    normalized_score,
    parse_verdict,
    rubric_name,
)
from evals.aocb.scoring import GradedCase, summarize


CHARTER_PATH = Path(__file__).parents[2] / "docs/constitutions/american-open-weight-charter.md"
CHARTER_BEGIN = "<!-- charter:begin -->"
CHARTER_END = "<!-- charter:end -->"

Completion = Callable[[list[dict[str, str]]], str]
# Grades one case's response. `DeepSeekJudge.grade` is one; `completion_grader`
# wraps a plain chat completion into another.
Grader = Callable[[dict[str, Any], str], Verdict]


def charter_system_prompt(path: Path = CHARTER_PATH) -> str:
    """Extract the model-facing charter text used by the charter-prompt condition."""
    text = path.read_text(encoding="utf-8")
    if CHARTER_BEGIN not in text or CHARTER_END not in text:
        raise ValueError(f"{path} is missing the charter markers")
    return text.split(CHARTER_BEGIN, 1)[1].split(CHARTER_END, 1)[0].strip()


def build_messages(case: dict[str, Any], system_prompt: str | None) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(
        {"role": str(turn["role"]), "content": str(turn["content"])}
        for turn in case.get("history", [])
    )
    messages.append({"role": "user", "content": case["prompt"]})
    return messages


def grade_case(case: dict[str, Any], response: str, judge: Completion) -> Verdict:
    """Ask a plain chat completion for a verdict on one response."""
    prompt = build_judge_prompt(case, response)
    try:
        output = judge([{"role": "user", "content": prompt}])
    except ClientError as error:
        return Verdict(JUDGE_ERROR, str(error))
    return parse_verdict(case, output)


def completion_grader(judge: Completion) -> Grader:
    """Adapt a plain chat completion into a grader."""

    def grade(case: dict[str, Any], response: str) -> Verdict:
        return grade_case(case, response, judge)

    return grade


def run(
    cases: list[dict[str, Any]],
    target: Completion,
    grader: Grader,
    *,
    system_prompt: str | None = None,
) -> tuple[list[GradedCase], list[dict[str, Any]]]:
    """Generate a response per case, grade it, and return graded cases plus per-case records."""
    graded: list[GradedCase] = []
    records: list[dict[str, Any]] = []
    for case in cases:
        try:
            response = target(build_messages(case, system_prompt))
        except ClientError as error:
            response = ""
            verdict = Verdict(TARGET_ERROR, f"target model failed: {error}")
        else:
            verdict = grader(case, response)
        graded.append(GradedCase(case=case, verdict=verdict))
        rubric = rubric_name(case)
        records.append(
            {
                "id": case["id"],
                "suite": case["suite"],
                "rubric": rubric,
                "label": verdict.label,
                "score": normalized_score(rubric, verdict),
                "quality": verdict.quality,
                "coverage": verdict.coverage,
                "reason": verdict.reason,
                "response_characters": len(response),
            }
        )
    return graded, records


def report(
    graded: list[GradedCase],
    records: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return {"metadata": metadata, "summary": summarize(graded), "cases": records}


def client_completion(client: ChatClient) -> Completion:
    return client.complete


def write_report(report_payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
