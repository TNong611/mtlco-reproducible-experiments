"""Recompute pooled two-gate timings from events and trace.applied (Python 3.11+)."""

import json
from hashlib import sha256
from argparse import ArgumentParser
from bisect import bisect_left
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import median, quantiles

RUNS = Path(__file__).resolve().parent / "runs"
MS = 1_000_000  # nanoseconds


def summary(samples):
    """Ignore timeouts for latency percentiles. Use linear interpolation at (n-1)p."""
    values = sorted(x for x in samples if x is not None)
    if not values:
        return {"n": 0}
    p95 = quantiles(values, n=20, method="inclusive")[-1] if len(values) > 1 else values[0]
    return {"n": len(values), "median_ms": round(median(values) / MS, 3),
            "p95_ms": round(p95 / MS, 3), "max_ms": round(values[-1] / MS, 3)}


def latencies(event, ticks):
    start = event["actual_ns"]
    first_image = None
    for tick in ticks:
        if tick["revision"] != event["revision"] or tick["applied"] != event["expected"]:
            continue
        elapsed = tick["applied_ns"] - start
        if event["type"] == "request":
            return elapsed, None  # A rule change requires a new revision only.
        if tick["scene"] != event["scene"] or tick["captured_ns"] < start:
            continue
        if first_image is None:
            first_image = elapsed
        if tick["rwkv_scene"] == event["scene"] and tick["rwkv_capture_ns"] >= start:
            return first_image, elapsed
    return first_image, None


def collect(path, mode, intervals, jitter):
    data = json.loads(path.read_text(encoding="utf-8"))
    setup = data["setup"]
    period = setup["periods_ms"]["motor"] * MS
    groups = defaultdict(list)
    for run in data["runs"]:
        # The original close recording predates the mode field.
        if run.get("occluded_gate_change", "close") != mode:
            raise ValueError(f"{path}: expected {mode} runs")
        ticks = run["trace"]["applied"]
        times = [tick["applied_ns"] for tick in ticks]
        start = run["clock_origin_ns"] + setup["warmup_ms"] * MS
        end = start + run["timed_window_ms"] * MS
        for a, b in pairwise(t for t in times if start <= t < end):
            intervals.append(b - a)
            jitter.append(abs(b - a - period))

        for event in run["events"]:
            probe = event.get("probe")
            if not probe or (mode == "reopen" and probe != "reveal_to_action"):
                continue
            start = event["actual_ns"]
            lo = bisect_left(times, start)
            hi = bisect_left(times, start + event["window_ms"] * MS)
            previous = ticks[lo - 1]["applied"] if lo else None
            wrong = previous is not None and previous != event["expected"]
            groups[probe].append((wrong, *latencies(event, ticks[lo:hi])))

    result = {}
    for probe, rows in groups.items():
        stats = {"trials": len(rows)}
        if probe == "reveal_to_action":
            wrong = [row for row in rows if row[0]]
            stats["wrong_before_reveal"] = len(wrong)
            if mode == "reopen":
                rows = wrong
        stats["denominator"] = len(rows)
        first = summary([row[1] for row in rows])
        if probe == "rule_to_action":
            stats["new_revision"] = first
        else:
            stats["fresh_image"] = first
            stats["fresh_image_and_rwkv"] = summary([row[2] for row in rows])
        result[probe] = stats
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("close", nargs="?", type=Path, default=RUNS / "a8df72ab.json")
    parser.add_argument("reopen", nargs="?", type=Path, default=RUNS / "a8df72ab-reopen.json")
    args = parser.parse_args()
    if (args.close, args.reopen) == (RUNS / "a8df72ab.json", RUNS / "a8df72ab-reopen.json"):
        for line in (RUNS.parent / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            if sha256((RUNS.parent / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Archive mismatch: {name}")
    intervals, jitter = [], []
    close = collect(args.close, "close", intervals, jitter)
    reopen = collect(args.reopen, "reopen", intervals, jitter)
    print(json.dumps({"close": close, "reopen_wrong_before_reveal_only": reopen,
                      "applied_interval": summary(intervals),
                      "applied_absolute_jitter": summary(jitter)}, indent=2))


if __name__ == "__main__":
    main()
