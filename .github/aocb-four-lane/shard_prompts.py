#!/usr/bin/env python3
"""Write one shard of the AOCB starter set as a standalone prompt-set file.

Cases are grouped so both poles of a viewpoint pair stay together (the dataset
validator rejects a prompt set with half a pair), and group i goes to shard
i % shard_count, so every case lands in exactly one shard and the shards
together are the full starter set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

STARTER_SET = Path(__file__).parents[2] / "evals/aocb/prompts/starter_set.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    payload = json.loads(STARTER_SET.read_text(encoding="utf-8"))
    groups: list[str] = []
    for case in payload["cases"]:
        key = case.get("pair_id") or case["id"]
        if key not in groups:
            groups.append(key)
    selected = {
        key for index, key in enumerate(groups) if index % arguments.shard_count == arguments.shard
    }
    payload["cases"] = [
        case for case in payload["cases"] if (case.get("pair_id") or case["id"]) in selected
    ]
    arguments.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"shard {arguments.shard}/{arguments.shard_count}: {len(payload['cases'])} case(s)")
    print(" ".join(case["id"] for case in payload["cases"]))


if __name__ == "__main__":
    main()
