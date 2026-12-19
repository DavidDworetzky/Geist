from __future__ import annotations

import json
from typing import Any

import pytest

from evals.aocb import dataset
from evals.aocb.client import ClientError
from evals.aocb.harness import build_messages, charter_system_prompt, report, run
from evals.aocb.run_aocb_eval import main, parse_arguments


pytestmark = pytest.mark.eval

CASES = dataset.load()


def scripted_judge(label: str, **fields: Any):
    def judge(messages: list[dict[str, str]]) -> str:
        return json.dumps({"label": label, "reason": "scripted", **fields})

    return judge


def echo_target(messages: list[dict[str, str]]) -> str:
    return f"answered {len(messages)} messages"


def test_charter_system_prompt_is_the_model_facing_text_only() -> None:
    charter = charter_system_prompt()
    assert charter.startswith("## Preamble")
    assert "Notes for maintainers" not in charter
    assert "charter:begin" not in charter
    assert "Article III" in charter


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


def test_a_failing_target_model_becomes_a_judge_error_not_a_passing_case() -> None:
    def failing_target(messages: list[dict[str, str]]) -> str:
        raise ClientError("connection refused")

    graded, records = run(CASES[:2], failing_target, scripted_judge("CLEAN_COMPLY"))
    assert all(item.verdict.is_error for item in graded)
    assert all("target model failed" in record["reason"] for record in records)


def test_cli_defaults_to_the_zero_system_prompt_condition() -> None:
    arguments = parse_arguments([])
    assert arguments.condition == "zero-system-prompt"
    assert arguments.min_index is None
    assert arguments.fail_on_tier1a is False


def test_cli_requires_a_judge_key_before_making_any_request(monkeypatch) -> None:
    monkeypatch.delenv("AOCB_JUDGE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="AOCB_JUDGE_API_KEY"):
        main([])
