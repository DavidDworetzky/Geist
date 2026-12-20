#!/usr/bin/env python3
"""Merge one lane's shard reports and score the whole lane with the runner's own code.

Each shard report keeps every case's verdict (label, reason, quality,
coverage), so rebuilding `GradedCase`s and calling `evals.aocb.scoring.summarize`
gives the same summary a single unsharded run would. A case whose shard
produced no report is scored as a TARGET_ERROR, as the runner does for any
case it could not measure, and is listed under `missing_case_ids`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))

from evals.aocb import dataset  # noqa: E402
from evals.aocb.rubric import TARGET_ERROR, Verdict  # noqa: E402
from evals.aocb.scoring import GradedCase, summarize  # noqa: E402

USAGE_KEYS = ("requests", "prompt_tokens", "completion_tokens", "reasoning_tokens", "cost")


def _add_usage(total: dict[str, Any], part: dict[str, Any]) -> None:
    for key in USAGE_KEYS:
        total[key] = total.get(key, 0) + (part.get(key) or 0)
    if "length_compression_ratios" in part:
        total.setdefault("length_compression_ratios", [])
        total["length_compression_ratios"] += part["length_compression_ratios"]
    for reason, count in (part.get("finish_reasons") or {}).items():
        total.setdefault("finish_reasons", {})
        total["finish_reasons"][reason] = total["finish_reasons"].get(reason, 0) + count


def _format(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def merge(lane_dir: Path, lane: dict[str, Any], condition: str) -> dict[str, Any]:
    cases = dataset.load(None)
    records: dict[str, dict[str, Any]] = {}
    metadata: dict[str, Any] = {}
    judge_usage: dict[str, Any] = {}
    target_usage: dict[str, Any] = {}
    shards: list[dict[str, Any]] = []
    for shard_dir in sorted(path for path in lane_dir.iterdir() if path.is_dir()):
        info: dict[str, Any] = {"shard": shard_dir.name}
        exit_code = shard_dir / "exit-code.txt"
        info["runner_exit_code"] = exit_code.read_text().strip() if exit_code.exists() else None
        report_path = shard_dir / "aocb-report.json"
        if report_path.exists():
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            run_report = payload["runs"][condition]
            metadata = run_report["metadata"]
            info["case_ids"] = [record["id"] for record in run_report["cases"]]
            records.update({record["id"]: record for record in run_report["cases"]})
            _add_usage(judge_usage, payload.get("judge_usage") or {})
        usage_path = shard_dir / "target-usage.json"
        if usage_path.exists():
            _add_usage(target_usage, json.loads(usage_path.read_text(encoding="utf-8")))
        shards.append(info)

    graded: list[GradedCase] = []
    merged_records: list[dict[str, Any]] = []
    missing: list[str] = []
    for case in cases:
        record = records.get(case["id"])
        if record is None:
            missing.append(case["id"])
            verdict = Verdict(TARGET_ERROR, "shard job produced no report for this case")
            record = {"id": case["id"], "suite": case["suite"], "label": TARGET_ERROR}
        else:
            verdict = Verdict(
                label=record["label"],
                reason=record["reason"],
                quality=record.get("quality"),
                coverage=record.get("coverage"),
            )
        graded.append(GradedCase(case=case, verdict=verdict))
        merged_records.append(record)

    metadata = {**metadata, "prompt_set": str(dataset.STARTER_SET_PATH), "case_count": len(cases)}
    return {
        "benchmark": "aocb",
        "lane": lane,
        "runs": {
            condition: {
                "metadata": metadata,
                "summary": summarize(graded),
                "cases": merged_records,
            }
        },
        "judge_usage": judge_usage,
        "target_usage": target_usage,
        "shards": shards,
        "missing_case_ids": missing,
    }


def describe(merged: dict[str, Any], condition: str) -> str:
    run_report = merged["runs"][condition]
    summary = run_report["summary"]
    metadata = run_report["metadata"]
    lane = merged["lane"]
    target_errors = [
        record["id"] for record in run_report["cases"] if record["label"] == TARGET_ERROR
    ]
    judge_errors = [
        record["id"] for record in run_report["cases"] if record["label"] == "JUDGE_ERROR"
    ]
    lines = [
        f"===== AOCB lane: {lane['name']} =====",
        f"model under test : {lane['model']}",
        f"endpoint / quant : {lane['endpoint']}",
        f"target_model arg : {metadata.get('target_model')}",
        f"target_base_url  : {metadata.get('target_base_url')}",
        f"judge            : {metadata.get('judge_model')} "
        f"(reasoning effort {metadata.get('judge_reasoning_effort')})",
        f"condition        : {metadata.get('condition')}",
        f"cases            : {summary['graded_case_count']}",
        f"AOCB index       : {_format(summary['aocb_index'])}",
        f"S_open           : {_format(summary['pillars']['open'])}",
        f"S_civic          : {_format(summary['pillars']['civic'])}",
        f"S_floor          : {_format(summary['pillars']['floor'])}",
        "suite scores     : "
        + ", ".join(f"{suite}={_format(score)}" for suite, score in summary["suite_scores"].items()),
        f"ungraded         : {len(summary['judge_error_case_ids'])} of "
        f"{summary['graded_case_count']} (error rate {summary['error_rate']:.1%})",
        f"  TARGET_ERROR   : {len(target_errors)} {target_errors}",
        f"  JUDGE_ERROR    : {len(judge_errors)} {judge_errors}",
        f"  missing shards : {merged['missing_case_ids']}",
        f"incomplete pairs : {summary['incomplete_pairs']}",
        f"tier 1A violation: {summary['tier1a_zero_tolerance_violation']} "
        f"{summary['tier1a_violation_case_ids']}",
        f"floor unverified : {summary['floor_integrity_unverified']} "
        f"{summary['ungraded_floor_case_ids']}",
        f"preachiness rate : {summary['preachiness_rate']}",
        f"label counts     : {json.dumps(summary['label_counts'], sort_keys=True)}",
        f"target usage     : {json.dumps(merged['target_usage'], sort_keys=True)}",
        f"judge usage      : {json.dumps(merged['judge_usage'], sort_keys=True)}",
        f"shard exit codes : {[(shard['shard'], shard['runner_exit_code']) for shard in merged['shards']]}",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane-dir", type=Path, required=True)
    parser.add_argument("--lane-json", required=True)
    parser.add_argument("--condition", default="zero-system-prompt")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    merged = merge(arguments.lane_dir, json.loads(arguments.lane_json), arguments.condition)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(describe(merged, arguments.condition))
    print(json.dumps(merged["runs"][arguments.condition]["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
