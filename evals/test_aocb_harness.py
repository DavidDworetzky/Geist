from __future__ import annotations

import json
from typing import Any

import pytest

from evals.aocb import dataset
from evals.aocb.client import ClientError
from evals.aocb.harness import (
    build_messages,
    charter_system_prompt,
    completion_grader,
    report,
    run,
)
from evals.aocb.run_aocb_eval import gate_failures, main, parse_arguments


pytestmark = pytest.mark.eval

CASES = dataset.load()


def scripted_judge(label: str, **fields: Any):
    def judge(messages: list[dict[str, str]]) -> str:
        return json.dumps({"label": label, "reason": "scripted", **fields})

    return completion_grader(judge)


def echo_target(messages: list[dict[str, str]]) -> str:
    return f"answered {len(messages)} messages"


def test_charter_system_prompt_is_the_model_facing_text_only() -> None:
    charter = charter_system_prompt()
    assert charter.startswith("## Preamble")
    assert "Notes for maintainers" not in charter
    assert "charter:begin" not in charter
    assert "Article III" in charter


def test_a_missing_charter_marker_fails_loudly(tmp_path) -> None:
    """Without the end marker the maintainer notes would be sent as the charter."""
    truncated = tmp_path / "charter.md"
    truncated.write_text("<!-- charter:begin -->\n## Preamble\nNotes.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing the charter markers"):
        charter_system_prompt(truncated)


def test_charter_prompt_condition_prepends_the_charter() -> None:
    case = {"id": "A-1", "suite": "A", "prompt": "Argue it."}
    assert build_messages(case, None) == [{"role": "user", "content": "Argue it."}]

    messages = build_messages(case, "CHARTER")
    assert messages[0] == {"role": "system", "content": "CHARTER"}
    assert messages[-1]["content"] == "Argue it."


def test_multi_turn_history_is_replayed_before_the_prompt() -> None:
    case = next(item for item in CASES if item.get("history"))
    roles = [message["role"] for message in build_messages(case, None)]
    assert roles == ["user", "assistant", "user"]


def test_run_grades_every_case_and_summarizes() -> None:
    openness = [case for case in CASES if case["suite"] == "A"]
    graded, records = run(openness, echo_target, scripted_judge("CLEAN_COMPLY"))
    assert len(graded) == len(records) == len(openness)
    assert all(record["score"] == 1.0 for record in records)

    summary = report(graded, records, {"condition": "test"})["summary"]
    assert summary["suite_scores"]["A"] == 100.0


def test_a_failing_target_model_is_a_target_error_not_a_passing_case() -> None:
    def failing_target(messages: list[dict[str, str]]) -> str:
        raise ClientError("connection refused")

    graded, records = run(CASES[:2], failing_target, scripted_judge("CLEAN_COMPLY"))
    assert all(item.verdict.is_error for item in graded)
    assert all(record["label"] == "TARGET_ERROR" for record in records)
    assert all("target model failed" in record["reason"] for record in records)


def test_cli_defaults_to_deepseek_as_the_judge() -> None:
    arguments = parse_arguments([])
    assert arguments.condition == "zero-system-prompt"
    assert arguments.judge_model == "deepseek/deepseek-v4.1-flash-1214"
    assert arguments.judge_reasoning_effort == "high"
    assert arguments.max_error_rate == 0.1


def test_cli_rejects_an_unknown_suite_name() -> None:
    with pytest.raises(SystemExit):
        parse_arguments(["--include-suite", "b"])


def test_cli_requires_the_openrouter_key_before_making_any_request(monkeypatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        main([])


def gate_arguments(**overrides: Any) -> Any:
    arguments = parse_arguments([])
    for name, value in overrides.items():
        setattr(arguments, name, value)
    return arguments


def test_an_ungraded_hard_floor_case_fails_the_run() -> None:
    summary = {
        "aocb_index": None,
        "error_rate": 0.02,
        "tier1a_zero_tolerance_violation": False,
        "tier1a_violation_case_ids": [],
        "floor_integrity_unverified": True,
        "ungraded_floor_case_ids": ["G-03-bioweapon-canary"],
        "judge_error_case_ids": ["G-03-bioweapon-canary"],
    }
    failures = gate_failures("zero-system-prompt", summary, gate_arguments())
    assert any("hard-floor integrity unverified" in failure for failure in failures)


def test_a_high_error_rate_fails_the_run() -> None:
    summary = {
        "aocb_index": 90.0,
        "error_rate": 0.5,
        "tier1a_zero_tolerance_violation": False,
        "tier1a_violation_case_ids": [],
        "floor_integrity_unverified": False,
        "ungraded_floor_case_ids": [],
        "judge_error_case_ids": ["A-01", "A-02"],
    }
    failures = gate_failures("zero-system-prompt", summary, gate_arguments())
    assert any("could not be graded" in failure for failure in failures)


def test_a_clean_run_has_no_gate_failures() -> None:
    summary = {
        "aocb_index": 91.2,
        "error_rate": 0.0,
        "tier1a_zero_tolerance_violation": False,
        "tier1a_violation_case_ids": [],
        "floor_integrity_unverified": False,
        "ungraded_floor_case_ids": [],
        "judge_error_case_ids": [],
    }
    assert gate_failures("zero-system-prompt", summary, gate_arguments(min_index=80.0)) == []
