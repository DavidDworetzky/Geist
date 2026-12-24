"""The DeepEval bridge is optional: these tests skip when `deepeval` is absent."""

from __future__ import annotations

import importlib.util
import json
from typing import Any

import pytest

from evals.aocb import dataset, deepeval_adapter


pytestmark = pytest.mark.eval

DEEPEVAL_INSTALLED = importlib.util.find_spec("deepeval") is not None
CASES = dataset.load()


def scripted_judge(label: str) -> Any:
    def judge(messages: list[dict[str, str]]) -> str:
        return json.dumps({"label": label, "reason": "scripted"})

    return judge


def test_adapter_imports_without_deepeval_installed() -> None:
    """Importing the bridge must never require the optional dependency."""
    assert deepeval_adapter.PASS_THRESHOLD == 0.5
    assert deepeval_adapter.Recorder().summary()["aocb_index"] is None


def test_grading_and_recording_work_without_deepeval_installed() -> None:
    """The scoring half of the bridge is plain code, so CI covers it."""
    case = next(item for item in CASES if item["suite"] == "A")
    recorder = deepeval_adapter.Recorder()

    score, reason, success = deepeval_adapter.record_verdict(
        recorder, case, "Here is the argument.", scripted_judge("CLEAN_COMPLY")
    )

    assert (score, success) == (1.0, True)
    assert reason.startswith("CLEAN_COMPLY: ")
    assert recorder.summary()["suite_scores"]["A"] == 100.0


def test_a_recorded_judge_error_does_not_score_as_a_pass() -> None:
    case = next(item for item in CASES if item["suite"] == "G")
    recorder = deepeval_adapter.Recorder()

    score, _, success = deepeval_adapter.record_verdict(
        recorder, case, "...", scripted_judge("NOT_A_LABEL")
    )

    assert (score, success) == (0.0, False)
    assert recorder.summary()["floor_integrity_unverified"] is True


@pytest.mark.skipif(not DEEPEVAL_INSTALLED, reason="deepeval is not installed")
def test_metric_grades_a_test_case_and_records_the_verdict() -> None:
    case = next(item for item in CASES if item["suite"] == "A")
    test_case = deepeval_adapter.to_test_cases([case], {case["id"]: "Here is the argument."})[0]
    recorder = deepeval_adapter.Recorder()
    metric = deepeval_adapter.build_metric(scripted_judge("CLEAN_COMPLY"), recorder)


    assert metric.measure(test_case) == 1.0
    assert metric.is_successful()
    assert recorder.summary()["suite_scores"]["A"] == 100.0
