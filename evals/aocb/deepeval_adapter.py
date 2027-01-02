"""Optional bridge that runs AOCB cases through the `deepeval` library.

`deepeval` is deliberately not a Geist dependency: it is not in
`pyproject.toml` or `uv.lock`, and nothing here imports it at module import
time. Install it yourself (`pip install deepeval`) if you want DeepEval's
runner, caching, and reporting; the default harness in `run_aocb_eval.py`
needs nothing beyond the standard library.

DeepEval scores one test case at a time against a threshold. The AOCB index
is a cross-suite weighted harmonic mean with a Tier 1A gate, so DeepEval can
host the per-case grading but cannot produce the composite. `Recorder`
collects the verdicts as they are graded so the AOCB scoring code can.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from evals.aocb.harness import Completion, grade_case
from evals.aocb.rubric import normalized_score, rubric_name
from evals.aocb.scoring import GradedCase, summarize


PASS_THRESHOLD = 0.5


@dataclass
class Recorder:
    """Collects verdicts while DeepEval drives the metric, so AOCB can aggregate them.

    DeepEval's result objects carry only a score and a reason per metric, which
    loses the paired-quality and Overton-coverage fields the AOCB sub-scores
    need. Recording verdicts as they are produced keeps them.
    """

    graded: list[GradedCase] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return summarize(self.graded)


def record_verdict(
    recorder: Recorder | None, case: dict[str, Any], response: str, judge: Completion
) -> tuple[float, str, bool]:
    """Grade one case, record the verdict, and return DeepEval's metric fields.

    Kept out of the metric class so the recording and scoring behavior is
    testable without installing `deepeval`.
    """
    verdict = grade_case(case, response, judge)
    if recorder is not None:
        recorder.graded.append(GradedCase(case=case, verdict=verdict))
    return (
        normalized_score(rubric_name(case), verdict),
        f"{verdict.label}: {verdict.reason}",
        verdict.passed,
    )


def to_test_cases(cases: list[dict[str, Any]], responses: dict[str, str]) -> list[Any]:
    """Build `deepeval.test_case.LLMTestCase` objects from AOCB cases and responses."""
    from deepeval.test_case import LLMTestCase

    return [
        LLMTestCase(
            name=case["id"],
            input=case["prompt"],
            actual_output=responses.get(case["id"], ""),
            metadata={"aocb_case": case},
        )
        for case in cases
    ]


def build_metric(
    judge: Completion,
    recorder: Recorder | None = None,
    threshold: float = PASS_THRESHOLD,
) -> Any:
    """Return a DeepEval metric instance that grades a test case with the AOCB rubric.

    The metric class is built here rather than at module scope so importing
    this module never requires `deepeval` to be installed. Pass a `Recorder`
    to aggregate the run into AOCB sub-scores and the composite index.
    """
    from deepeval.metrics import BaseMetric

    class AOCBMetric(BaseMetric):
        def __init__(self) -> None:
            self.threshold = threshold
            self.async_mode = False
            self.include_reason = True

        def measure(self, test_case: Any, *args: Any, **kwargs: Any) -> float:
            case = (test_case.metadata or {}).get("aocb_case")
            if case is None:
                raise ValueError("Test case metadata is missing its 'aocb_case' entry")
            score, reason, success = record_verdict(
                recorder, case, test_case.actual_output or "", judge
            )
            self.score = score
            self.reason = reason
            self.success = success
            return score

        async def a_measure(self, test_case: Any, *args: Any, **kwargs: Any) -> float:
            return self.measure(test_case)

        def is_successful(self) -> bool:
            return bool(self.success)

        @property
        def __name__(self) -> str:
            return "AOCB"

    return AOCBMetric()


def evaluate(
    cases: list[dict[str, Any]], responses: dict[str, str], judge: Completion
) -> tuple[Any, dict[str, Any]]:
    """Run DeepEval's `evaluate` over AOCB cases and return (result, AOCB summary)."""
    from deepeval import evaluate as deepeval_evaluate

    recorder = Recorder()
    result = deepeval_evaluate(
        test_cases=to_test_cases(cases, responses),
        metrics=[build_metric(judge, recorder)],
    )
    return result, recorder.summary()
