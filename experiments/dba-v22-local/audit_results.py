"""Recompute MTLCO summaries and the grid ridge probe from archived records."""

from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

import rwkv_feedback_attribution as feedback
import rwkv_hidden_flip_experiment as flip
import rwkv_chain_ablation as base
import grid_noise_experiment as grid
from memory_probe import classify, score
import torch
import vision_spatial_experiment as vision


ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def equal_results(actual, recorded):
    # Python versions can differ by a last bit when averaging floats.
    if type(actual) is not type(recorded):
        return False
    if isinstance(actual, float):
        return isclose(actual, recorded, rel_tol=1e-12, abs_tol=1e-12)
    if isinstance(actual, dict):
        return actual.keys() == recorded.keys() and all(
            equal_results(actual[key], recorded[key]) for key in actual)
    if isinstance(actual, list):
        return len(actual) == len(recorded) and all(
            equal_results(a, b) for a, b in zip(actual, recorded))
    return actual == recorded


def audit_vision():
    result = {}
    paths = [ROOT / "vision_spatial_results.json", *sorted(ROOT.glob("vision_spatial_ablation_*.json"))]
    for path in paths:
        record = load(path)
        summary = vision.aggregate(record["runs"], tuple(record["counts"]))
        assert equal_results(summary, record["summary"]), path.name
        same_predictions = all(run["test"] == run["fp16_test"] for run in record["runs"])
        result[path.name] = {"summary": summary, "identical_fp16_test": same_predictions}
    return result


def audit_grid():
    result = {}
    for name in ("grid_noise_results.json", "grid_noise_ablation_results.json"):
        record = load(ROOT / name)
        summary = grid.summarize(record["runs"], tuple(record["variants"]), tuple(record["modes"]))
        assert equal_results(summary, record["summary"]), name
        result[name] = summary

    _, histories = grid.make_noise_histories()
    serialized = json.dumps([asdict(history) for history in histories], sort_keys=True, separators=(",", ":"))
    identity = sha256(serialized.encode()).hexdigest()
    cache = torch.load(grid.CACHE_PATH, map_location="cpu", weights_only=True)
    assert cache["cache_key"][1] == identity
    assert all(load(ROOT / name)["data_sha256"] == identity for name in result)
    features = cache["features"].double()
    train = [i for i, history in enumerate(histories) if history.split.startswith("train_")]
    labels = torch.tensor([histories[i].open_mask for i in train])
    for name in ("test", "long_test", "ood_test"):
        test = [i for i, history in enumerate(histories) if history.split == name]
        actual = [histories[i].open_mask for i in test]
        predicted = classify(features[train], labels, features[test]).tolist()
        result[name] = score(predicted, actual)
    return result


def audit_rwkv():
    result = {}
    paths = sorted(ROOT.glob("rwkv_hidden_flip*_results.json"))
    paths += sorted(ROOT.glob("rwkv_feedback_attribution_*.json"))
    for path in paths:
        record = load(path)
        cfg = record["config"]
        hidden_flip = "steady_accuracy" in record
        reveal = cfg.get("reveal_mode", "random") if hidden_flip else "never"
        if hidden_flip and "neverhidden" in path.name:
            assert reveal == "never"
        sections = {}
        for name in (("steady", "change") if hidden_flip else ("change",)):
            tracks, meta = flip.build_fixtures(name, cfg["tracks_per_condition"], 45017,
                                               flip=name == "change", reveal_mode=reveal,
                                               flip_gate_mode=cfg.get("test_mode", "hidden"))
            flip.verify_fixtures(tracks, meta)
            runs = record["runs"][name] if hidden_flip else record["runs"]
            accuracy = base.aggregate(tracks, runs)[0]
            assert accuracy == record[name + "_accuracy"], (path.name, name)
            for label, subgroup in record.get("accuracy_by_fixture_type", {}).items():
                indices = [i for i, info in enumerate(meta) if info["shortcut_trap"] ==
                           (label == "visible_gate_closed")]
                sub_runs = [{"fit": run["fit"], "traces": {
                    mode: [run["traces"][mode][i] for i in indices] for mode in base.MODES}}
                    for run in runs]
                sub_accuracy = base.aggregate([tracks[i] for i in indices], sub_runs)[0]["partial"]
                assert sub_accuracy == subgroup, (path.name, label)
            sections[name] = {
                "partial": accuracy["partial"],
                "window_counts": flip.window_counts(tracks, runs, meta),
                "feedback_in_occlusion": feedback.feedback_counts(runs, meta),
            }
        result[path.name] = sections
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    result = {
        "vision": audit_vision(),
        "grid": audit_grid(),
        "rwkv": audit_rwkv(),
        "rwkv_window_categories": list(flip.CATEGORIES),
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Recomputed 7 visual summaries, 2 grid summaries, the CPU probe, and 5 RWKV records. {args.output}")


if __name__ == "__main__":
    main()
