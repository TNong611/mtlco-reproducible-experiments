"""Evaluate online state updates separately from recalled Notebook rules."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path
import time

import torch

import grid_experiment as grid
from memory_probe import classify
from rwkv_runtime import TorchEngine


RESULTS = grid.ROOT / "role_split_results.json"
NOTEBOOK_RESULTS = grid.ROOT / "notebook_role_results.json"


def make_streams():
    streams = []
    for split, count, seed in (("train", 12, 1201), ("test", 8, 1202)):
        rng = random.Random(seed)
        for group in range(count):
            updated = group % 2
            other = 1 - updated
            old_scan = grid.scan(other, rng.randrange(2))
            background = tuple(f"Wheel reading {rng.randrange(100, 999)}." for _ in range(2 + group % 3))
            for before in range(4):
                events = (old_scan, *background,
                          grid.scan(updated, (before >> updated) & 1),
                          grid.scan(other, (before >> other) & 1))
                assert grid.scan_bits(events) == before
                streams.append({"split": split, "group": group, "before": before,
                                "updated_gate": updated, "events": events})
    return streams


def observe(engine, events, state):
    tokens = engine.pipeline.encode("\n".join(events) + "\n")
    _, state = engine.model.forward(tokens, state)
    return state


def dynamic_experiment(model_path):
    if not torch.cuda.is_available():
        raise RuntimeError("The existing RWKV-7 extraction path requires CUDA.")
    torch.set_num_threads(4)
    os.environ["RWKV_JIT_ON"] = "1"
    streams = make_streams()
    start = time.perf_counter()
    engine = TorchEngine(model_path)
    feature_rows = []

    def record(state, mask, stream):
        feature_rows.append({"state": grid.pool_state(state), "mask": mask, "split": stream["split"]})
        return len(feature_rows) - 1

    comparisons = []
    with torch.inference_mode():
        for index, stream in enumerate(streams, 1):
            mask, gate = stream["before"], stream["updated_gate"]
            state = observe(engine, stream["events"], None)
            before_index = record(state, mask, stream)
            for changed in (False, True):
                current = mask ^ (int(changed) << gate)
                event = grid.scan(gate, (current >> gate) & 1)
                next_state = observe(engine, (event,), [value.clone() for value in state])
                after_index = record(next_state, current, stream)
                if stream["split"] == "test":
                    comparisons.append({"group": stream["group"], "updated_gate": gate, "changed": changed,
                                        "was": mask, "now": current,
                                        "before_index": before_index, "after_index": after_index})
            if index % 16 == 0:
                print(f"RWKV streaming paths {index}/{len(streams)}", flush=True)
    backbone = engine.identity
    del engine
    torch.cuda.empty_cache()
    fit = [row for row in feature_rows if row["split"] == "train"]
    held_out = [i for i, row in enumerate(feature_rows) if row["split"] == "test"]
    predictions = classify(torch.stack([row["state"] for row in fit]).double(),
                           torch.tensor([row["mask"] for row in fit]),
                           torch.stack([feature_rows[i]["state"] for i in held_out]).double())
    by_row = dict(zip(held_out, predictions.tolist()))
    samples = []
    for comparison in comparisons:
        before = by_row[comparison.pop("before_index")]
        after = by_row[comparison.pop("after_index")]
        latest_only = comparison["now"] & (1 << comparison["updated_gate"])
        samples.append({**comparison, "estimated_was": before, "estimated_now": after,
                        "latest_frame_estimate": latest_only})

    pairs = {False: 0, True: 0}
    correct_pairs = {False: 0, True: 0}
    for sample in samples:
        changed = sample["changed"]
        pairs[changed] += 1
        correct_pairs[changed] += (sample["estimated_was"] == sample["was"]
                                   and sample["estimated_now"] == sample["now"])
    dynamic = {
        "device": torch.cuda.get_device_name(0), "backbone": backbone,
        "data_sha256": hashlib.sha256(json.dumps(streams, sort_keys=True).encode()).hexdigest(),
        "training_state_snapshots": len(fit), "test_paths": len(held_out) // 3,
        "test_transitions": len(samples),
        "current_state_correct": sum(s["estimated_now"] == s["now"] for s in samples),
        "before_state_correct": sum(by_row[i] == feature_rows[i]["mask"] for i in held_out[::3]),
        "flip_pairs_correct": correct_pairs[True], "flip_pairs": pairs[True],
        "stable_pairs_correct": correct_pairs[False], "stable_pairs": pairs[False],
        "latest_frame_correct": sum(s["latest_frame_estimate"] == s["now"] for s in samples),
        "elapsed_seconds": time.perf_counter() - start,
        "protocol": "Gate readings alternate. At the scored time the other gate was observed one scan earlier. "
                    "One frozen recurrent state is branched into a fresh changed reading and a fresh unchanged reading. "
                    "Fit a ridge readout on disjoint background groups. No Notebook fields enter this readout.",
    }
    return {"dynamic": dynamic, "dynamic_samples": samples}


def integrate(samples, rules):
    assert set(rule["expected_mask"] for rule in rules) == {0, 1, 2, 3}
    assert len({rule["key"] for rule in rules}) == len(rules)
    names = ("online_plus_notebook", "latest_frame_plus_notebook", "unrefreshed_state_plus_notebook",
             "online_plus_old_rule", "oracle_current_plus_notebook")
    totals = {name: {"correct": 0, "total": 0, "invalid_route": 0} for name in names}
    changed_targets = 0
    for sample in samples:
        for rule in rules:
            expected = rule["expected_mask"]
            recalled = rule["retrieved_mask"]
            older = rule.get("audited_prior_mask")
            if recalled is not None:
                assert recalled in range(4)
            if older is not None:
                assert older in range(4)
            for preference in (0, 1):
                live = sample["now"] & expected
                gold = grid.route(live, preference)
                changed_targets += gold != grid.route(sample["was"] & expected, preference)
                cases = {
                    "online_plus_notebook": (sample["estimated_now"], recalled),
                    "latest_frame_plus_notebook": (sample["latest_frame_estimate"], recalled),
                    "unrefreshed_state_plus_notebook": (sample["estimated_was"], recalled),
                    "online_plus_old_rule": (sample["estimated_now"], older),
                    "oracle_current_plus_notebook": (sample["now"], recalled),
                }
                for name, (state, permission) in cases.items():
                    if permission is None and name == "online_plus_old_rule":
                        continue
                    action = grid.WAIT if permission is None else grid.route(state & permission, preference)
                    totals[name]["total"] += 1
                    totals[name]["correct"] += action == gold
                    totals[name]["invalid_route"] += action != grid.WAIT and not (live & (1 << action))
    return {
        "rule_count": len(rules),
        "retrieval_correct": sum(r["retrieved_mask"] == r["expected_mask"] for r in rules),
        "rule_result_sha256": hashlib.sha256(NOTEBOOK_RESULTS.read_bytes()).hexdigest(),
        "action_targets_changed_after_gate_update": changed_targets,
        "results": totals,
        "protocol": "Cross held-out streamed state updates with recalled rules and two route preferences. "
                    "A deterministic route policy combines the learned state estimate and the retrieved permission mask.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=grid.MODEL_PATH)
    command = parser.add_mutually_exclusive_group()
    command.add_argument("--state-only", action="store_true")
    command.add_argument("--combine-only", action="store_true")
    args = parser.parse_args()
    if args.combine_only:
        report = json.loads(RESULTS.read_text(encoding="utf-8"))
    else:
        report = dynamic_experiment(args.model)
    if not args.state_only:
        rules = json.loads(NOTEBOOK_RESULTS.read_text(encoding="utf-8"))["rules"]
        report["integration"] = integrate(report["dynamic_samples"], rules)
    pending = RESULTS.with_suffix(".tmp")
    pending.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pending.replace(RESULTS)
    print(json.dumps({k: v for k, v in report.items() if k != "dynamic_samples"}, indent=2))


if __name__ == "__main__":
    main()
