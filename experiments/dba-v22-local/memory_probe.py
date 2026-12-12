"""Check whether the cached long-suffix RWKV states remain linearly readable."""

import hashlib
import json
from dataclasses import asdict

import torch
from torch.nn.functional import one_hot

import grid_experiment as grid


REGULARIZATION = 0.1


def classify(train, labels, test):
    # Normalize from this fold's training features only. Fit a dual ridge probe.
    mean = train.mean(0)
    scale = train.std(0, unbiased=False).clamp_min(1e-5)
    train = ((train - mean) / scale).clamp(-10, 10)
    test = ((test - mean) / scale).clamp(-10, 10)
    kernel = (train @ train.T) / train.shape[1]
    targets = one_hot(labels, 4).to(train.dtype)
    weights = torch.linalg.solve(kernel + REGULARIZATION * torch.eye(len(train), dtype=train.dtype), targets)
    return ((test @ train.T) @ weights).argmax(1)


def score(predictions, actual):
    correct = 0
    for predicted, observed in zip(predictions, actual):
        for allowed, preference in grid.REMOTE_CASES:
            correct += grid.route(predicted & allowed, preference) == grid.route(observed & allowed, preference)
    return {
        "gate_correct": sum(p == a for p, a in zip(predictions, actual)),
        "gate_total": len(actual),
        "route_correct": correct,
        "route_total": len(actual) * len(grid.REMOTE_CASES),
    }


def main():
    torch.set_num_threads(4)
    histories = grid.make_histories()
    raw = json.dumps([asdict(h) for h in histories], sort_keys=True, separators=(",", ":"))
    data_sha = hashlib.sha256(raw.encode()).hexdigest()
    cache = torch.load(grid.ROOT / "grid_states.pt", map_location="cpu", weights_only=True)
    assert cache["cache_key"][1] == data_sha
    features = cache["features"].double()
    groups = sorted({h.group for h in histories if h.split == "test"})
    modes = {"short_only": ("test",), "long_only": ("long_test",), "mixed": ("test", "long_test")}
    folds = {mode: {"test": [], "long_test": []} for mode in modes}
    for group in groups:
        for mode, fit_splits in modes.items():
            train = [i for i, h in enumerate(histories) if h.split in fit_splits and h.group != group]
            labels = torch.tensor([histories[i].open_mask for i in train])
            for split in ("test", "long_test"):
                test = [i for i, h in enumerate(histories) if h.split == split and h.group == group]
                actual = [histories[i].open_mask for i in test]
                observed = classify(features[train], labels, features[test]).tolist()
                folds[mode][split].append({"group": group, **score(observed, actual)})
    fields = ("gate_correct", "gate_total", "route_correct", "route_total")
    summary = {mode: {split: {key: sum(fold[key] for fold in results) for key in fields}
                      for split, results in splits.items()} for mode, splits in folds.items()}
    report = {
        "purpose": "Post-hoc diagnosis using the original held-out cohort as cross-validation data",
        "protocol": "Leave one paired nuisance group out; exclude its short and long versions from fitting",
        "regularization": REGULARIZATION, "group_count": len(groups), "data_sha256": data_sha,
        "summary": summary, "folds": folds,
    }
    (grid.ROOT / "memory_probe_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
