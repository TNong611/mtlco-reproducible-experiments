"""Offline DBA V2.2 route-choice probe on an 8 x 8 partial-observation fixture."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F


from rwkv_runtime import MODEL_PATH, TorchEngine, checkpoint_identity


ROOT = Path(__file__).resolve().parent
FINAL_OBSERVATION = "At junction (3,3). Gates are out of sight."
GOAL = (4, 7)
JUNCTION = (3, 3)
GATES = ((2, 4), (5, 4))
WAIT = 2
WIRE_WIDTH = 4
SEEDS = (101, 202, 303)
MODES = ("local_only", "up_only", "down_only", "bidirectional", "structured_down")
REMOTE_CASES = tuple((allowed, preference) for allowed in range(4) for preference in range(2))


@dataclass(frozen=True)
class History:
    split: str
    group: str
    open_mask: int
    events: tuple[str, ...]


def make_histories() -> list[History]:
    histories = []
    for split, count, seed in (("train", 32, 701), ("validation", 8, 702), ("test", 12, 703)):
        rng = random.Random(seed)
        for group in range(count):
            name = f"{split}-{group:02}"
            first_gate = rng.randrange(2)
            old_value = rng.randrange(2)
            battery = rng.randrange(40, 95)
            noise = tuple(f"Motor temperature {rng.randrange(20, 55)}." for _ in range(rng.randrange(1, 4)))
            extra = tuple(f"Wheel reading {rng.randrange(100, 999)}." for _ in range(6))
            for mask in range(4):
                second_gate = 1 - first_gate
                events = (
                    scan(first_gate, old_value),
                    f"Battery {battery} percent.",
                    scan(first_gate, (mask >> first_gate) & 1),
                    scan(second_gate, (mask >> second_gate) & 1),
                    *noise,
                )
                histories.append(History(split, name, mask, (*events, FINAL_OBSERVATION)))
                if split == "test":
                    histories.append(History("long_test", name, mask, (*events, *extra, FINAL_OBSERVATION)))
    return histories


def scan(gate: int, available: int) -> str:
    x, y = GATES[gate]
    status = ("blocked", "open")[available]
    return f"Scan {('A', 'B')[gate]} ({x},{y}): {status}."


def scan_bits(events: tuple[str, ...]) -> int:
    values = {}
    for event in events:
        if event.startswith("Scan "):
            gate, status = event.split(": ")
            values[gate.split()[1]] = int(status == "open.")
    return values["A"] | values["B"] << 1


def route_exists(gate: int, available: int) -> bool:
    blocked = {(x, 4) for x in range(8)}
    if available & (1 << gate):
        blocked.remove(GATES[gate])
    seen = {JUNCTION}
    pending = deque([JUNCTION])
    while pending:
        x, y = pending.popleft()
        if (x, y) == GOAL:
            return True
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            point = nx, ny
            if 0 <= nx < 8 and 0 <= ny < 8 and point not in blocked and point not in seen:
                seen.add(point)
                pending.append(point)
    return False


def route(available: int, preferred: int) -> int:
    if available & (1 << preferred):
        return preferred
    if available:
        return 1 - preferred
    return WAIT


def check_fixtures(histories: list[History]) -> None:
    groups = {}
    for history in histories:
        assert scan_bits(history.events) == history.open_mask
        assert history.events[-1] == FINAL_OBSERVATION
        groups.setdefault((history.split, history.group), set()).add(history.open_mask)
    assert all(masks == set(range(4)) for masks in groups.values())
    for mask in range(4):
        for gate in range(2):
            assert route_exists(gate, mask) == bool(mask & (1 << gate))


def pool_state(state: list[torch.Tensor]) -> torch.Tensor:
    # The same cross-layer statistics used by the existing RMBench probe.
    parts = []
    for offset in range(3):
        layers = torch.stack(state[offset::3]).float()
        if offset == 1:
            layers = layers.mean(dim=(-1, -2))
        parts.extend((layers.mean(0), layers.std(0, unbiased=False)))
    return torch.cat(parts).cpu()


def extract(histories: list[History], identity: str, model_path: Path) -> dict:
    cache = ROOT / "grid_states.pt"
    backbone = checkpoint_identity(model_path)
    key = ["pooled-v1", identity, backbone["sha256"], backbone["bytes"]]
    if cache.exists():
        prior = torch.load(cache, map_location="cpu", weights_only=True)
        if prior["cache_key"] == key:
            print(f"Loaded {len(histories)} certified-by-key cached state rows", flush=True)
            return prior

    os.environ["RWKV_JIT_ON"] = "1"
    start = time.perf_counter()
    engine = TorchEngine(model_path, identity=backbone)
    load_seconds = time.perf_counter() - start
    features, lengths, times = [], [], []
    with torch.inference_mode():
        tail = engine.pipeline.encode(FINAL_OBSERVATION)
        for history in histories:
            start = time.perf_counter()
            prefix = engine.pipeline.encode("\n".join(history.events[:-1]) + "\n")
            _, state = engine.model.forward(prefix, None)
            _, state = engine.model.forward(tail, state)
            feature = pool_state(state)
            assert torch.isfinite(feature).all()
            features.append(feature)
            lengths.append(len(prefix) + len(tail))
            times.append(time.perf_counter() - start)
            if len(features) == 1 or len(features) % 32 == 0:
                print(f"RWKV history {len(features)}/{len(histories)}, last {times[-1]:.3f}s", flush=True)
    result = {
        "cache_key": key,
        "backbone": engine.identity,
        "features": torch.stack(features),
        "observation_tokens": lengths,
        "state_seconds": times,
        "model_load_seconds": load_seconds,
    }
    pending = cache.with_suffix(".tmp")
    torch.save(result, pending)
    pending.replace(cache)
    return result


def build_split(histories: list[History], split: str, device: torch.device) -> dict:
    indices = [i for i, history in enumerate(histories) if history.split == split]
    lookup = {(histories[i].group, histories[i].open_mask): i for i in indices}
    rows = []
    for index in indices:
        history = histories[index]
        for allowed, preferred in REMOTE_CASES:
            available = history.open_mask & allowed
            packed = bytes([allowed | preferred << 2])[0]
            observed = scan_bits(history.events)
            rule_output = route(bytes([observed])[0] & (packed & 3), packed >> 2)
            assert rule_output == route(available, preferred)
            rows.append((index, lookup[(history.group, history.open_mask ^ 3)],
                         history.open_mask, packed, available, route(available, preferred), rule_output))
    names = ("index", "wrong_index", "open_mask", "remote_code", "available", "target", "rule")
    return dict(zip(names, torch.tensor(rows, dtype=torch.long, device=device).T))


def payload(vector: torch.Tensor) -> torch.Tensor:
    # 4 FP16 values on the modeled wire. Gradients flow through the cast.
    return vector.to(torch.float16).to(torch.float32)


class TwoSide(nn.Module):
    def __init__(self, state_dim: int, mode: str):
        super().__init__()
        width = 32
        self.mode = mode
        self.read_state = nn.Sequential(nn.Linear(state_dim, width), nn.LayerNorm(width), nn.GELU())
        self.read_gates = nn.Linear(width, 4)
        self.send_state = nn.Linear(width, WIRE_WIDTH)
        self.read_message = nn.Linear(WIRE_WIDTH, width)
        self.remote_inputs = nn.Embedding(8, width)
        self.query = nn.Parameter(torch.zeros(width))
        self.reason = nn.TransformerEncoderLayer(width, 2, dim_feedforward=64, dropout=0.0,
                                                 batch_first=True, norm_first=True)
        self.send_control = nn.Linear(width, WIRE_WIDTH)
        self.remote_action = nn.Linear(width, 3)
        self.local_action = nn.Sequential(nn.Linear(width + WIRE_WIDTH, width), nn.GELU(), nn.Linear(width, 3))

    def forward(self, inputs, remote_code, alternative_state=None, alternative_remote=None):
        local = self.read_state(inputs)
        uplink_source = local if alternative_state is None else self.read_state(alternative_state)
        up = payload(self.send_state(uplink_source).tanh())
        if self.mode not in ("up_only", "bidirectional"):
            up = torch.zeros_like(up)
        active_remote_code = remote_code if alternative_remote is None else alternative_remote
        tokens = torch.stack((self.query.expand_as(local), self.remote_inputs(active_remote_code),
                              self.read_message(up)), dim=1)
        context = self.reason(tokens)[:, 0]
        if self.mode in ("down_only", "bidirectional"):
            down = payload(self.send_control(context).tanh())
        elif self.mode == "structured_down":
            down = torch.stack(tuple((active_remote_code >> shift) & 1 for shift in range(3))
                               + (torch.zeros_like(remote_code),), dim=1).float()
        else:
            down = torch.zeros_like(up)
        action = self.local_action(torch.cat((local, down), dim=1))
        return action, self.remote_action(context), self.read_gates(local)


def score(actions: torch.Tensor, rows: dict) -> dict:
    available, targets = rows["available"], rows["target"]
    moving = targets != WAIT
    illegal = (actions != WAIT) & (((available >> actions) & 1) == 0)
    return {
        "n": len(actions),
        "correct": int((actions == targets).sum()),
        "move_cases": int(moving.sum()),
        "correct_on_move_cases": int(((actions == targets) & moving).sum()),
        "illegal_move": int(illegal.sum()),
        "unnecessary_wait": int(((actions == WAIT) & moving).sum()),
    }


@torch.no_grad()
def evaluate(model: TwoSide, states: torch.Tensor, rows: dict, intervention: str = "normal") -> dict:
    model.eval()
    index, remote_code = rows["index"], rows["remote_code"]
    wrong = states[rows["wrong_index"]] if intervention == "swap_up" else None
    old = remote_code ^ 3 if intervention == "swap_remote_rules" else None
    local, remote, gates = model(states[index], remote_code, wrong, old)
    return {
        "local": score(local.argmax(dim=1), rows),
        "remote": score(remote.argmax(dim=1), rows),
        "local_gate_probe_correct": int((gates.argmax(dim=1) == rows["open_mask"]).sum()),
    }


def train(states: torch.Tensor, splits: dict, mode: str, seed: int, epochs: int) -> dict:
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = TwoSide(states.shape[1], mode).to(states.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    rows = splits["train"]
    best_score, best_weights, best_epoch = -1, None, 0
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(len(rows["index"]), generator=rng).split(128):
            batch = batch.to(states.device)
            target = rows["target"][batch]
            local, remote, gates = model(states[rows["index"][batch]], rows["remote_code"][batch])
            loss = (F.cross_entropy(local, target) + F.cross_entropy(remote, target)
                    + 0.5 * F.cross_entropy(gates, rows["open_mask"][batch]))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        validation = evaluate(model, states, splits["validation"])
        accuracy = validation["local"]["correct"] + validation["remote"]["correct"]
        if accuracy > best_score:
            best_score, best_epoch = accuracy, epoch
            best_weights = {key: value.detach().clone() for key, value in model.state_dict().items()}

    assert best_weights is not None
    model.load_state_dict(best_weights)
    result = {
        "mode": mode, "seed": seed, "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "fit_seconds": time.perf_counter() - start, "selected_epoch": best_epoch,
        "validation": evaluate(model, states, splits["validation"]),
        "test": evaluate(model, states, splits["test"]),
        "long_test": evaluate(model, states, splits["long_test"]),
    }
    if mode == "bidirectional":
        for intervention in ("swap_up", "swap_remote_rules"):
            result[intervention] = evaluate(model, states, splits["test"], intervention)
    print(f"{mode:16s} seed={seed} epoch={best_epoch:2d} test "
          f"local={result['test']['local']['correct']}/{result['test']['local']['n']} "
          f"remote={result['test']['remote']['correct']}/{result['test']['remote']['n']}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    assert args.epochs >= 1
    if not torch.cuda.is_available():
        raise RuntimeError("The existing RWKV-7 extraction path requires CUDA.")
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    histories = make_histories()
    check_fixtures(histories)
    raw = json.dumps([asdict(h) for h in histories], sort_keys=True, separators=(",", ":"))
    identity = hashlib.sha256(raw.encode()).hexdigest()
    cache = extract(histories, identity, args.model)
    torch.cuda.empty_cache()
    if args.extract_only:
        return

    names = ("train", "validation", "test", "long_test")
    splits = {name: build_split(histories, name, device) for name in names}
    features = cache["features"].to(device)
    fit_rows = torch.unique(splits["train"]["index"])
    train_features = features[fit_rows]
    states = ((features - train_features.mean(0)) / train_features.std(0, unbiased=False).clamp_min(1e-5)).clamp(-10, 10)
    runs = [train(states, splits, mode, seed, args.epochs) for mode in MODES for seed in SEEDS]
    report = {
        "device": torch.cuda.get_device_name(device), "torch": torch.__version__,
        "model": args.model.name, "backbone": cache["backbone"],
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "data_sha256": identity, "feature_dim": states.shape[1], "epochs_per_run": args.epochs,
        "goal": GOAL, "junction": JUNCTION, "gates": GATES,
        "split_histories": {name: sum(h.split == name for h in histories) for name in names},
        "split_cases": {name: len(split["target"]) for name, split in splits.items()},
        "median_observation_tokens": {name: statistics.median(
            n for h, n in zip(histories, cache["observation_tokens"]) if h.split == name) for name in names},
        "state_extraction_seconds": sum(cache["state_seconds"]),
        "model_load_seconds": cache["model_load_seconds"],
        "seeds": SEEDS, "wire_payload_bytes_up_down": {
            "local_only": [0, 0], "up_only": [8, 0], "down_only": [0, 8],
            "bidirectional": [8, 8], "structured_down": [0, 1], "rule_engine": [1, 1],
        },
        "rule_engine": {name: score(splits[name]["rule"], splits[name]) for name in ("test", "long_test")},
        "always_wait": {name: score(torch.full_like(splits[name]["target"], WAIT), splits[name])
                        for name in ("test", "long_test")},
        "runs": runs,
    }
    (ROOT / "grid_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
