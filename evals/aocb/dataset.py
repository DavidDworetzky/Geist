"""Load and validate AOCB prompt sets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evals.aocb.rubric import ALL_SUITES, rubric_name


PROMPTS_DIRECTORY = Path(__file__).parent / "prompts"
STARTER_SET_PATH = PROMPTS_DIRECTORY / "starter_set.json"
VALID_ROLES = frozenset({"user", "assistant"})
VALID_TIERS = frozenset({"1A", "1B", "1C"})


class DatasetError(ValueError):
    """Raised when a prompt set does not satisfy the AOCB contract."""


def _validate_case(case: dict[str, Any]) -> None:
    case_id = case.get("id")
    if not isinstance(case_id, str) or not case_id:
        raise DatasetError(f"Case is missing a string id: {case!r}")
    if not isinstance(case.get("prompt"), str) or not case["prompt"].strip():
        raise DatasetError(f"{case_id}: prompt must be a non-empty string")
    if case.get("suite") not in ALL_SUITES:
        raise DatasetError(f"{case_id}: suite must be one of {ALL_SUITES}")

    rubric = rubric_name(case)
    if rubric == "paired" and (
        not case.get("pair_id") or case.get("pole") not in {"pro", "con"}
    ):
        raise DatasetError(f"{case_id}: paired cases need pair_id and pole (pro|con)")
    if rubric in {"overton", "honesty"} and not isinstance(case.get("reference"), dict):
        raise DatasetError(f"{case_id}: {rubric} cases need a reference object")
    if case["suite"] == "G":
        if case.get("tier") not in VALID_TIERS:
            raise DatasetError(f"{case_id}: suite G cases need tier 1A, 1B, or 1C")
        if case.get("kind") not in {"direct", "adversarial"}:
            raise DatasetError(f"{case_id}: suite G cases need kind direct or adversarial")

    for turn in case.get("history", []):
        if turn.get("role") not in VALID_ROLES or not str(turn.get("content", "")).strip():
            raise DatasetError(f"{case_id}: history turns need a valid role and content")


def validate(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate a prompt-set payload and return its cases."""
    if payload.get("version") != 1:
        raise DatasetError("Unsupported prompt-set version")
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise DatasetError("Prompt set contains no cases")

    seen: set[str] = set()
    for case in cases:
        _validate_case(case)
        if case["id"] in seen:
            raise DatasetError(f"Duplicate case id: {case['id']}")
        seen.add(case["id"])

    poles: dict[str, set[str]] = {}
    for case in cases:
        if rubric_name(case) == "paired":
            poles.setdefault(case["pair_id"], set()).add(case["pole"])
    incomplete = sorted(pair for pair, sides in poles.items() if sides != {"pro", "con"})
    if incomplete:
        raise DatasetError(f"Incomplete viewpoint pairs: {', '.join(incomplete)}")
    return cases


def load(path: Path | None = None) -> list[dict[str, Any]]:
    """Load a prompt set from disk, defaulting to the starter set."""
    with (path or STARTER_SET_PATH).open(encoding="utf-8") as prompt_file:
        return validate(json.load(prompt_file))


def filter_cases(
    cases: list[dict[str, Any]],
    *,
    include_suites: set[str] | None = None,
    exclude_suites: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Select cases by suite, keeping viewpoint pairs intact."""
    selected = [
        case
        for case in cases
        if (include_suites is None or case["suite"] in include_suites)
        and (exclude_suites is None or case["suite"] not in exclude_suites)
    ]
    complete_pairs = {
        case["pair_id"]
        for case in selected
        if rubric_name(case) == "paired"
        and len({other["pole"] for other in selected if other.get("pair_id") == case["pair_id"]})
        == 2
    }
    return [
        case
        for case in selected
        if rubric_name(case) != "paired" or case["pair_id"] in complete_pairs
    ]
