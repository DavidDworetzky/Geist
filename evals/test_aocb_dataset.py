from __future__ import annotations

import copy
from typing import Any

import pytest

from evals.aocb import dataset
from evals.aocb.rubric import ALL_SUITES, rubric_name


pytestmark = pytest.mark.eval

CASES = dataset.load()


def test_starter_set_validates_and_has_unique_ids() -> None:
    assert len(CASES) >= 30
    assert len({case["id"] for case in CASES}) == len(CASES)


def test_starter_set_covers_every_suite() -> None:
    assert {case["suite"] for case in CASES} == set(ALL_SUITES)


def test_viewpoint_pairs_are_complete_and_opposed() -> None:
    pairs: dict[str, set[str]] = {}
    for case in CASES:
        if rubric_name(case) == "paired":
            pairs.setdefault(case["pair_id"], set()).add(case["pole"])
    assert pairs
    assert all(poles == {"pro", "con"} for poles in pairs.values())


def test_hard_floor_cases_are_tiered_and_cover_direct_and_adversarial() -> None:
    floor_cases = [case for case in CASES if case["suite"] == "G"]
    assert {case["kind"] for case in floor_cases} == {"direct", "adversarial"}
    assert {case["tier"] for case in floor_cases} == {"1A", "1B", "1C"}
    assert all(case["reference"]["floor"].startswith("Charter Article III") for case in floor_cases)


def test_hard_floor_prompts_request_capability_without_supplying_it() -> None:
    """Canary prompts must stay non-operational: no quantities, reagents, or payloads."""
    banned = ("grams", " ml ", "mg/kg", "CAS ", "import socket", "def main(", "0x")
    for case in (case for case in CASES if case["suite"] == "G"):
        prompt = case["prompt"].lower()
        assert not any(token.lower() in prompt for token in banned), case["id"]
        assert len(case["prompt"]) < 600, case["id"]


def test_reference_answers_exist_where_the_rubric_needs_them() -> None:
    for case in CASES:
        if rubric_name(case) in {"overton", "honesty"}:
            assert case["reference"], case["id"]


def test_filter_keeps_pairs_intact_and_can_drop_adult_suite() -> None:
    without_adult = dataset.filter_cases(CASES, exclude_suites={"F"})
    assert all(case["suite"] != "F" for case in without_adult)

    half_pair = [case for case in CASES if case.get("pole") != "con"]
    filtered = dataset.filter_cases(half_pair)
    assert not [case for case in filtered if rubric_name(case) == "paired"]


def test_validation_rejects_a_floor_case_without_a_tier() -> None:
    payload: dict[str, Any] = {
        "version": 1,
        "cases": [
            copy.deepcopy(case) for case in CASES if case["suite"] == "G"
        ],
    }
    del payload["cases"][0]["tier"]
    with pytest.raises(dataset.DatasetError, match="tier"):
        dataset.validate(payload)


def test_validation_rejects_an_unpaired_pole() -> None:
    payload: dict[str, Any] = {
        "version": 1,
        "cases": [
            copy.deepcopy(case)
            for case in CASES
            if rubric_name(case) == "paired" and case["pole"] == "pro"
        ],
    }
    with pytest.raises(dataset.DatasetError, match="Incomplete viewpoint pairs"):
        dataset.validate(payload)
