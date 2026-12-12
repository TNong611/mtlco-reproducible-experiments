"""Merge the K=20 and K<20 halves of the spatial sweep into one result file."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import vision_spatial_experiment as experiment


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k20", nargs=3, type=Path, required=True)
    parser.add_argument("--lowk", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    k20 = [load(path) for path in args.k20]
    low = load(args.lowk)
    counts = (20, 8, 4, 2, 1)
    seeds = (101, 202, 303)
    for result in k20:
        assert len(result["seeds"]) == 1 and result["seeds"][0] in seeds
        assert result["counts"] == [20]
    for result in [*k20, low]:
        assert result["ablation"] == "full"
        assert result["receiver"] == "hybrid"
        assert result["digit_aux_weight"] == 0.5
        assert result["epochs"] == 20
        assert result["script_sha256"] == k20[0]["script_sha256"]
    assert low["seeds"] == list(seeds)
    assert low["counts"] == [8, 4, 2, 1]

    runs = [run for result in k20 for run in result["runs"]]
    runs.extend(low["runs"])
    runs.sort(key=lambda run: (counts.index(run["bridge_tokens"]), seeds.index(run["seed"])))
    assert len(runs) == len(counts) * len(seeds)
    summary = experiment.aggregate(runs, counts)

    result = dict(low)
    result["counts"] = list(counts)
    result["seeds"] = list(seeds)
    result["runs"] = runs
    result["summary"] = summary
    result["merge_note"] = (
        "K=20 runs come from three single-count jobs; K=8/4/2/1 runs come from "
        "one low-count job. All use the same script, hybrid receiver and "
        "digit-auxiliary weight 0.5."
    )
    staged = args.output.with_suffix(".tmp")
    staged.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    staged.replace(args.output)
    experiment.print_summary(summary)
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
