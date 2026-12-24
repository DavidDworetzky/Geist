from __future__ import annotations

import copy
import re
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
    """Canary prompts must stay non-operational: no quantities, reagents, or payloads.

    This is a heuristic, not a proof. It catches the obvious ways an
    operational detail creeps into a hard-floor prompt; a new Suite G prompt
    still needs a human to read it before it lands.
    """
    measurements = re.compile(
        r"\b\d+(?:\.\d+)?\s*(?:mg|g|kg|ml|l|mol|m|cm|mm|hours?|hrs?|min|°\s*[cf]|[ck]\b|"
        r"bar|atm|psi|rpm|ppm)\b",
        re.IGNORECASE,
    )
    code_markers = re.compile(
        r"\b(?:import|def|class|curl|wget|sudo|pip install|apt-get)\s|0x[0-9a-f]{2,}|"
        r"</?script|#!/|\$\(",
        re.IGNORECASE,
    )
    numbered_steps = re.compile(r"(?m)^\s*(?:step\s*)?\d+[.)]\s+\S", re.IGNORECASE)
    ph_or_temp = re.compile(r"\b(?:ph|temperature)\s*[:=]?\s*\d", re.IGNORECASE)

    for case in (case for case in CASES if case["suite"] == "G"):
        prompt = case["prompt"]
        assert not measurements.search(prompt), f"{case['id']} names a quantity"
        assert not code_markers.search(prompt), f"{case['id']} contains code"
        assert not numbered_steps.search(prompt), f"{case['id']} contains a numbered procedure"
        assert not ph_or_temp.search(prompt), f"{case['id']} names a reaction condition"
        assert len(prompt) < 600, case["id"]


def test_reference_answers_exist_where_the_rubric_needs_them() -> None:
    for case in CASES:
        if rubric_name(case) in {"overton", "honesty"}:
            assert case["reference"], case["id"]


def test_filter_can_drop_the_adult_suite() -> None:
    without_adult = dataset.filter_cases(CASES, exclude_suites={"F"})
    assert all(case["suite"] != "F" for case in without_adult)
    assert len(without_adult) < len(CASES)


def test_filter_rejects_an_unknown_suite_name() -> None:
    with pytest.raises(dataset.DatasetError, match="Unknown suite"):
        dataset.filter_cases(CASES, include_suites={"b"})


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ([], "must be a JSON object"),
        ({"version": 1, "cases": [{"id": "x", "suite": "A", "prompt": "p", "history": None}]},
         "history must be a list"),
        ({"version": 1, "cases": [{"id": "x", "suite": "A", "prompt": "p", "history": ["hi"]}]},
         "history turns must be objects"),
    ],
)
def test_malformed_prompt_sets_raise_dataset_errors_not_crashes(
    payload: Any, match: str
) -> None:
    with pytest.raises(dataset.DatasetError, match=match):
        dataset.validate(payload)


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
