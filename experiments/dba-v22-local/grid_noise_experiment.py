"""Retrain the 8 B bidirectional grid interface against irrelevant sensors.

The v5 report (sections 4.1-4.2) shows a clean-history local route accuracy of
99.4%, falling to 60.0% when six wheel readings are appended.  A post-hoc linear
probe still recovers 40/48 gate states from the same frozen RWKV cache, so the
recurrent state keeps the information; the interface was trained only on clean
59-token histories and overfits their length and absolute step count.

This script extends ``grid_experiment.py`` with three changes:

1. mixed-distractor curriculum: clean, 6-noise and 12-noise histories 1:1:1;
2. a training-only linear head on the 4 FP16 uplink scalars that predicts the
   two true gate states with BCE;
3. LayerNorm plus p=0.2 observation-feature dropout before the communication
   adapter.

The frozen RWKV features are extracted once and reused by every variant, so
the ablation isolates the interface changes.  The evaluation keeps the same
384 cases, the 168 move cases, the 3 seeds, and the swap-up / swap-rules
causal interventions as the v5 run.

Run:
    py -3.14 grid_noise_experiment.py --variants full --modes local_only,up_only,down_only,bidirectional,structured_down
    py -3.14 grid_noise_experiment.py --variants baseline,curriculum,curriculum_aux,curriculum_norm --modes bidirectional
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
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

from grid_experiment import (
    FINAL_OBSERVATION,
    GOAL,
    JUNCTION,
    GATES,
    MODEL_PATH,
    REMOTE_CASES,
    SEEDS,
    WAIT,
    WIRE_WIDTH,
    History,
    build_split,
    check_fixtures,
    make_histories,
    payload,
    pool_state,
    score,
)

from rwkv_runtime import TorchEngine, checkpoint_identity


ROOT = Path(__file__).resolve().parent
CACHE_PATH = ROOT / "grid_noise_states.pt"
EPOCHS = 30
BATCH = 128
WIDTH = 32
ALL_MODES = ("local_only", "up_only", "down_only", "bidirectional", "structured_down")
ALL_VARIANTS = ("baseline", "curriculum", "curriculum_aux", "curriculum_norm", "full")
AUX_WEIGHT = 1.0
DROPOUT = 0.2


# ---------------------------------------------------------------------------
# Histories and distractors


def wheel(rng: random.Random) -> str:
    return f"Wheel reading {rng.randrange(100, 999)}."


def imu_ax(rng: random.Random) -> str:
    return f"Ax {rng.uniform(-2.0, 2.0):.1f}."


def imu_gz(rng: random.Random) -> str:
    return f"Gz {rng.uniform(-180.0, 180.0):.0f}."


def motor_current(rng: random.Random) -> str:
    return f"Cur {rng.uniform(0.0, 8.0):.1f}A."


def motor_temp(rng: random.Random) -> str:
    return f"Temp {rng.randrange(20, 55)}C."


SIX_KINDS = (wheel, imu_ax, imu_gz)
TWELVE_KINDS = (
    wheel,
    imu_ax,
    imu_gz,
    wheel,
    imu_ax,
    imu_gz,
    wheel,
    imu_ax,
    imu_gz,
    motor_temp,
    motor_temp,
    motor_current,
)
WHEEL_ONLY = (wheel,)


def noise_events(count: int, rng: random.Random, kinds) -> tuple[str, ...]:
    return tuple(kinds[index % len(kinds)](rng) for index in range(count))


def append_noise(
    events: tuple[str, ...], noise: tuple[str, ...]
) -> tuple[str, ...]:
    """Append distractors immediately before the final query (the v5 +6 shape)."""
    return tuple(events[:-1]) + tuple(noise) + (events[-1],)


def insert_noise(
    events: tuple[str, ...], noise: tuple[str, ...], rng: random.Random
) -> tuple[str, ...]:
    """Insert distractors at random positions, always before the final query."""
    body = list(events[:-1])
    final = events[-1]
    for event in noise:
        body.insert(rng.randrange(len(body) + 1), event)
    return tuple(body) + (final,)


def make_noise_histories() -> tuple[list[History], list[History]]:
    """Build clean, append-6, random-6, append-12 and random-12 variants.

    The v5 +6 evaluation appends six wheel readings immediately before the
    final query.  Training only on random insertions leaves that exact shape
    out of distribution; the first pass showed a 72% ceiling on it.  Each base
    history now contributes two clean rows, two +6 rows (append and random)
    and two +12 rows (append and random), so the category mix remains 1:1:1
    while both noise placements are covered.
    """
    base = make_histories()
    check_fixtures(base)
    histories: list[History] = []

    def variants(history: History, prefix: str, offset: int) -> None:
        histories.append(replace(history, split=f"{prefix}_clean_a"))
        histories.append(replace(history, split=f"{prefix}_clean_b"))
        append6 = noise_events(6, random.Random(offset + 1), WHEEL_ONLY)
        histories.append(
            replace(history, split=f"{prefix}_six_append", events=append_noise(history.events, append6))
        )
        histories.append(
            replace(
                history,
                split=f"{prefix}_six_random",
                events=insert_noise(
                    history.events,
                    noise_events(6, random.Random(offset + 2), SIX_KINDS),
                    random.Random(offset + 2),
                ),
            )
        )
        append12 = noise_events(12, random.Random(offset + 3), TWELVE_KINDS)
        histories.append(
            replace(history, split=f"{prefix}_twelve_append", events=append_noise(history.events, append12))
        )
        histories.append(
            replace(
                history,
                split=f"{prefix}_twelve_random",
                events=insert_noise(
                    history.events,
                    noise_events(12, random.Random(offset + 4), TWELVE_KINDS),
                    random.Random(offset + 4),
                ),
            )
        )

    for index, history in enumerate(base):
        if history.split == "train":
            variants(history, "train", 10_000 + index * 17)
        elif history.split == "validation":
            variants(history, "validation", 20_000 + index * 17)
        elif history.split == "test":
            histories.append(replace(history, split="test"))
            histories.append(
                replace(
                    history,
                    split="ood_test",
                    events=insert_noise(
                        history.events,
                        noise_events(12, random.Random(30_000 + index * 17), TWELVE_KINDS),
                        random.Random(30_000 + index * 17),
                    ),
                )
            )
        elif history.split == "long_test":
            histories.append(replace(history, split="long_test"))
        else:
            raise AssertionError(history.split)
    check_fixtures(histories)
    return base, histories


# ---------------------------------------------------------------------------
# Frozen RWKV feature extraction


def extract(histories: list[History], identity: str, model_path: Path) -> dict:
    backbone = checkpoint_identity(model_path)
    key = ["pooled-v1-noise", identity, backbone["sha256"], backbone["bytes"]]
    if CACHE_PATH.exists():
        prior = torch.load(CACHE_PATH, map_location="cpu", weights_only=True)
        if prior["cache_key"] == key:
            print(f"Loaded {len(histories)} cached state rows", flush=True)
            return prior

    os.environ["RWKV_JIT_ON"] = "1"
    start = time.perf_counter()
    engine = TorchEngine(model_path, identity=backbone)
    load_seconds = time.perf_counter() - start
    features, lengths, times = [], [], []
    tail = engine.pipeline.encode(FINAL_OBSERVATION)
    with torch.inference_mode():
        for index, history in enumerate(histories):
            started = time.perf_counter()
            prefix = engine.pipeline.encode("\n".join(history.events[:-1]) + "\n")
            _, state = engine.model.forward(prefix, None)
            _, state = engine.model.forward(tail, state)
            feature = pool_state(state)
            assert torch.isfinite(feature).all()
            features.append(feature)
            lengths.append(len(prefix) + len(tail))
            times.append(time.perf_counter() - started)
            if index == 0 or (index + 1) % 32 == 0:
                print(
                    f"RWKV history {index + 1}/{len(histories)}, "
                    f"last {times[-1]:.3f}s",
                    flush=True,
                )
    result = {
        "cache_key": key,
        "backbone": engine.identity,
        "features": torch.stack(features),
        "observation_tokens": lengths,
        "state_seconds": times,
        "model_load_seconds": load_seconds,
    }
    pending = CACHE_PATH.with_suffix(".tmp")
    torch.save(result, pending)
    pending.replace(CACHE_PATH)
    return result


def concatenate(parts: list[dict]) -> dict:
    return {name: torch.cat([part[name] for part in parts]) for name in parts[0]}


def make_splits(histories: list[History], device: torch.device) -> dict:
    names = (
        "train_clean_a",
        "train_clean_b",
        "train_six_append",
        "train_six_random",
        "train_twelve_append",
        "train_twelve_random",
        "validation_clean_a",
        "validation_clean_b",
        "validation_six_append",
        "validation_six_random",
        "validation_twelve_append",
        "validation_twelve_random",
        "test",
        "long_test",
        "ood_test",
    )
    splits = {name: build_split(histories, name, device) for name in names}
    splits["train_all"] = concatenate(
        [
            splits["train_clean_a"],
            splits["train_clean_b"],
            splits["train_six_append"],
            splits["train_six_random"],
            splits["train_twelve_append"],
            splits["train_twelve_random"],
        ]
    )
    splits["validation_all"] = concatenate(
        [
            splits["validation_clean_a"],
            splits["validation_clean_b"],
            splits["validation_six_append"],
            splits["validation_six_random"],
            splits["validation_twelve_append"],
            splits["validation_twelve_random"],
        ]
    )
    return splits


# ---------------------------------------------------------------------------
# Interface model


class TwoSideNoise(nn.Module):
    def __init__(
        self,
        state_dim: int,
        mode: str,
        *,
        input_norm: bool = False,
        dropout: bool = False,
        auxiliary: bool = False,
    ):
        super().__init__()
        self.mode = mode
        self.input_norm = nn.LayerNorm(state_dim) if input_norm else nn.Identity()
        self.observation_dropout = nn.Dropout(DROPOUT) if dropout else nn.Identity()
        self.read_state = nn.Sequential(
            nn.Linear(state_dim, WIDTH), nn.LayerNorm(WIDTH), nn.GELU()
        )
        self.read_gates = nn.Linear(WIDTH, 4)
        self.send_state = nn.Linear(WIDTH, WIRE_WIDTH)
        self.read_message = nn.Linear(WIRE_WIDTH, WIDTH)
        self.remote_inputs = nn.Embedding(8, WIDTH)
        self.query = nn.Parameter(torch.zeros(WIDTH))
        self.reason = nn.TransformerEncoderLayer(
            WIDTH,
            2,
            dim_feedforward=64,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.send_control = nn.Linear(WIDTH, WIRE_WIDTH)
        self.remote_action = nn.Linear(WIDTH, 3)
        self.local_action = nn.Sequential(
            nn.Linear(WIDTH + WIRE_WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, 3)
        )
        self.aux_gates = nn.Linear(WIRE_WIDTH, 2) if auxiliary else None

    def encode(self, state: torch.Tensor) -> torch.Tensor:
        return self.read_state(self.observation_dropout(self.input_norm(state)))

    def forward(
        self,
        inputs: torch.Tensor,
        remote_code: torch.Tensor,
        alternative_state: torch.Tensor | None = None,
        alternative_remote: torch.Tensor | None = None,
    ):
        local = self.encode(inputs)
        uplink_source = local if alternative_state is None else self.encode(alternative_state)
        up = payload(self.send_state(uplink_source).tanh())
        if self.mode not in ("up_only", "bidirectional"):
            up = torch.zeros_like(up)
        active_remote_code = remote_code if alternative_remote is None else alternative_remote
        tokens = torch.stack(
            (
                self.query.expand_as(local),
                self.remote_inputs(active_remote_code),
                self.read_message(up),
            ),
            dim=1,
        )
        context = self.reason(tokens)[:, 0]
        if self.mode in ("down_only", "bidirectional"):
            down = payload(self.send_control(context).tanh())
        elif self.mode == "structured_down":
            down = torch.stack(
                tuple((active_remote_code >> shift) & 1 for shift in range(3))
                + (torch.zeros_like(remote_code),),
                dim=1,
            ).float()
        else:
            down = torch.zeros_like(up)
        action = self.local_action(torch.cat((local, down), dim=1))
        auxiliary = self.aux_gates(up) if self.aux_gates is not None else None
        return action, self.remote_action(context), self.read_gates(local), auxiliary


# ---------------------------------------------------------------------------
# Evaluation and training


@torch.no_grad()
def evaluate_model(
    model: TwoSideNoise,
    states: torch.Tensor,
    rows: dict,
    intervention: str = "normal",
) -> dict:
    model.eval()
    index, remote_code = rows["index"], rows["remote_code"]
    wrong = states[rows["wrong_index"]] if intervention == "swap_up" else None
    old = remote_code ^ 3 if intervention == "swap_remote_rules" else None
    local, remote, gates, _ = model(states[index], remote_code, wrong, old)
    return {
        "local": score(local.argmax(dim=1), rows),
        "remote": score(remote.argmax(dim=1), rows),
        "local_gate_probe_correct": int((gates.argmax(dim=1) == rows["open_mask"]).sum()),
    }


def rows_for(splits: dict, prefix: str, conditions: tuple[str, ...]) -> dict:
    return concatenate([splits[f"{prefix}_{condition}"] for condition in conditions])


CLEAN = ("clean_a", "clean_b")
SIX = ("six_append", "six_random")
TWELVE = ("twelve_append", "twelve_random")
ALL_CONDITIONS = CLEAN + SIX + TWELVE

VARIANTS = {
    "baseline": {
        "train": ("clean_a",),
        "validation": ("clean_a",),
        "input_norm": False,
        "dropout": False,
        "auxiliary": False,
    },
    "curriculum": {
        "train": ALL_CONDITIONS,
        "validation": ALL_CONDITIONS,
        "input_norm": False,
        "dropout": False,
        "auxiliary": False,
    },
    "curriculum_aux": {
        "train": ALL_CONDITIONS,
        "validation": ALL_CONDITIONS,
        "input_norm": False,
        "dropout": False,
        "auxiliary": True,
    },
    "curriculum_norm": {
        "train": ALL_CONDITIONS,
        "validation": ALL_CONDITIONS,
        "input_norm": True,
        "dropout": True,
        "auxiliary": False,
    },
    "full": {
        "train": ALL_CONDITIONS,
        "validation": ALL_CONDITIONS,
        "input_norm": True,
        "dropout": True,
        "auxiliary": True,
    },
}


def train(
    states: torch.Tensor,
    splits: dict,
    mode: str,
    seed: int,
    epochs: int,
    variant: str,
    device: torch.device,
) -> dict:
    config = VARIANTS[variant]
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = TwoSideNoise(
        states.shape[1],
        mode,
        input_norm=config["input_norm"],
        dropout=config["dropout"],
        auxiliary=config["auxiliary"],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    rows = rows_for(splits, "train", config["train"])
    validation_rows = rows_for(splits, "validation", config["validation"])
    gate_bits = torch.stack(
        (
            (rows["open_mask"] >> 0) & 1,
            (rows["open_mask"] >> 1) & 1,
        ),
        dim=1,
    ).float()
    best_score, best_epoch, best_weights = -1.0, 0, None
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(len(rows["index"]), generator=generator).split(BATCH):
            batch = batch.to(device)
            target = rows["target"][batch]
            local, remote, gates, auxiliary = model(
                states[rows["index"][batch]], rows["remote_code"][batch]
            )
            loss = (
                F.cross_entropy(local, target)
                + F.cross_entropy(remote, target)
                + 0.5 * F.cross_entropy(gates, rows["open_mask"][batch])
            )
            if (
                auxiliary is not None
                and config["auxiliary"]
                and mode in ("up_only", "bidirectional")
            ):
                loss = loss + AUX_WEIGHT * F.binary_cross_entropy_with_logits(
                    auxiliary, gate_bits[batch]
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        validation = evaluate_model(model, states, validation_rows)
        score_value = validation["local"]["correct"] + validation["remote"]["correct"]
        if score_value > best_score:
            best_score, best_epoch = score_value, epoch
            best_weights = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }
    assert best_weights is not None
    model.load_state_dict(best_weights)
    evaluation = {
        name: evaluate_model(model, states, splits[name])
        for name in ("test", "long_test", "ood_test")
    }
    evaluation["swap_up"] = evaluate_model(model, states, splits["test"], "swap_up")
    evaluation["swap_remote_rules"] = evaluate_model(
        model, states, splits["test"], "swap_remote_rules"
    )
    evaluation["long_test_swap_up"] = evaluate_model(
        model, states, splits["long_test"], "swap_up"
    )
    evaluation["long_test_swap_remote_rules"] = evaluate_model(
        model, states, splits["long_test"], "swap_remote_rules"
    )
    print(
        f"{variant:17s} {mode:16s} seed={seed} epoch={best_epoch:2d} "
        f"clean={evaluation['test']['local']['correct']}/{evaluation['test']['remote']['correct']} "
        f"+6={evaluation['long_test']['local']['correct']}/{evaluation['long_test']['remote']['correct']} "
        f"+12={evaluation['ood_test']['local']['correct']}/{evaluation['ood_test']['remote']['correct']} "
        f"move6={evaluation['long_test']['local']['correct_on_move_cases']}/"
        f"{evaluation['long_test']['local']['move_cases']}",
        flush=True,
    )
    return {
        "variant": variant,
        "mode": mode,
        "seed": seed,
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "selected_epoch": best_epoch,
        "validation_score": best_score,
        "fit_seconds": time.perf_counter() - start,
        "validation": evaluate_model(model, states, validation_rows),
        "evaluation": evaluation,
    }


def summarize(runs: list[dict], variants: tuple[str, ...], modes: tuple[str, ...]) -> list[dict]:
    summary = []
    for variant in variants:
        for mode in modes:
            group = [
                run
                for run in runs
                if run["variant"] == variant and run["mode"] == mode
            ]
            if not group:
                continue
            entry = {
                "variant": variant,
                "mode": mode,
                "seeds": [run["seed"] for run in group],
                "trainable_parameters": group[0]["trainable_parameters"],
            }
            for condition in ("test", "long_test", "ood_test"):
                for side in ("local", "remote"):
                    values = [
                        run["evaluation"][condition][side]["correct"]
                        / run["evaluation"][condition][side]["n"]
                        for run in group
                    ]
                    entry[f"{condition}_{side}_mean"] = sum(values) / len(values)
                    entry[f"{condition}_{side}_min"] = min(values)
                    entry[f"{condition}_{side}_max"] = max(values)
                hits = [
                    run["evaluation"][condition]["local"]["correct_on_move_cases"]
                    for run in group
                ]
                entry[f"{condition}_move_cases"] = group[0]["evaluation"][condition][
                    "local"
                ]["move_cases"]
                entry[f"{condition}_move_hits_mean"] = sum(hits) / len(hits)
                entry[f"{condition}_move_hits"] = hits
            for intervention in ("swap_up", "swap_remote_rules"):
                for side in ("local", "remote"):
                    values = [
                        run["evaluation"][intervention][side]["correct"]
                        / run["evaluation"][intervention][side]["n"]
                        for run in group
                    ]
                    entry[f"{intervention}_{side}_mean"] = sum(values) / len(values)
            summary.append(entry)
    return summary


def print_summary(summary: list[dict]) -> None:
    print(
        "\nvariant            mode             clean L/U      +6 L/U        "
        "+12 L/U       move+6"
    )
    for entry in summary:
        print(
            f"{entry['variant']:17s} {entry['mode']:16s} "
            f"{100 * entry['test_local_mean']:5.1f}/{100 * entry['test_remote_mean']:5.1f}  "
            f"{100 * entry['long_test_local_mean']:5.1f}/{100 * entry['long_test_remote_mean']:5.1f}  "
            f"{100 * entry['ood_test_local_mean']:5.1f}/{100 * entry['ood_test_remote_mean']:5.1f}  "
            f"{entry['long_test_move_hits_mean']:5.1f}/{entry['long_test_move_cases']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", default="full")
    parser.add_argument("--modes", default="local_only,up_only,down_only,bidirectional,structured_down")
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    variants = tuple(value for value in args.variants.split(",") if value)
    modes = tuple(value for value in args.modes.split(",") if value)
    seeds = tuple(int(value) for value in args.seeds.split(",") if value)
    if not variants or any(value not in VARIANTS for value in variants):
        parser.error(f"variants must be drawn from {tuple(VARIANTS)}")
    if not modes or any(value not in ALL_MODES for value in modes):
        parser.error(f"modes must be drawn from {ALL_MODES}")
    if args.epochs < 1:
        parser.error("epochs must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen RWKV extraction path requires CUDA.")
    torch.set_num_threads(4)
    device = torch.device("cuda:0")

    base, histories = make_noise_histories()
    raw = json.dumps([asdict(history) for history in histories], sort_keys=True, separators=(",", ":"))
    identity = hashlib.sha256(raw.encode()).hexdigest()
    cache = extract(histories, identity, args.model)
    print(f"Extracted {len(histories)} histories with {cache['backbone']}", flush=True)
    torch.cuda.empty_cache()

    splits = make_splits(histories, device)
    features = cache["features"].to(device)
    fit_rows = torch.unique(splits["train_all"]["index"])
    train_features = features[fit_rows]
    states = (
        (features - train_features.mean(0))
        / train_features.std(0, unbiased=False).clamp_min(1e-5)
    ).clamp(-10, 10)

    runs = [
        train(states, splits, mode, seed, args.epochs, variant, device)
        for variant in variants
        for mode in modes
        for seed in seeds
    ]
    summary = summarize(runs, variants, modes)
    token_medians = {
        name: statistics.median(
            count
            for history, count in zip(histories, cache["observation_tokens"])
            if history.split == name
        )
        for name in (
            "train_clean_a",
            "train_clean_b",
            "train_six_append",
            "train_six_random",
            "train_twelve_append",
            "train_twelve_random",
            "validation_clean_a",
            "validation_clean_b",
            "validation_six_append",
            "validation_six_random",
            "validation_twelve_append",
            "validation_twelve_random",
            "test",
            "long_test",
            "ood_test",
        )
    }
    output = args.output
    if output is None:
        output = (
            ROOT / "grid_noise_results.json"
            if variants == ("full",)
            else ROOT / "grid_noise_ablation_results.json"
        )
    result = {
        "protocol": (
            "Frozen RWKV-7 1.5B features are shared by all variants. Curriculum variants "
            "use clean, 6-noise and 12-noise histories 1:1:1; the full "
            "variant also adds LayerNorm, p=0.2 feature dropout and a training-only "
            "2-bit BCE head on the 4 FP16 uplink scalars. Evaluation reuses the v5 "
            "384 cases, the 168 move cases, the three seeds and both causal swaps."
        ),
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "model": args.model.name,
        "backbone": cache["backbone"],
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "base_script_sha256": hashlib.sha256(
            (ROOT / "grid_experiment.py").read_bytes()
        ).hexdigest(),
        "data_sha256": identity,
        "epochs": args.epochs,
        "batch": BATCH,
        "width": WIDTH,
        "wire_width": WIRE_WIDTH,
        "aux_weight": AUX_WEIGHT,
        "dropout": DROPOUT,
        "seeds": list(seeds),
        "variants": list(variants),
        "modes": list(modes),
        "goal": GOAL,
        "junction": JUNCTION,
        "gates": GATES,
        "split_histories": {
            name: sum(history.split == name for history in histories)
            for name in token_medians
        },
        "split_cases": {
            name: len(rows["target"]) for name, rows in splits.items()
        },
        "observation_token_medians": token_medians,
        "state_extraction_seconds": sum(cache["state_seconds"]),
        "model_load_seconds": cache["model_load_seconds"],
        "wire_payload_bytes_up_down": {
            "local_only": [0, 0],
            "up_only": [8, 0],
            "down_only": [0, 8],
            "bidirectional": [8, 8],
            "structured_down": [0, 1],
            "rule_engine": [1, 1],
        },
        "rule_engine": {
            name: score(splits[name]["rule"], splits[name])
            for name in ("test", "long_test", "ood_test")
        },
        "always_wait": {
            name: score(torch.full_like(splits[name]["target"], WAIT), splits[name])
            for name in ("test", "long_test", "ood_test")
        },
        "v5_reference": {
            "clean_local": 0.994,
            "clean_remote": 0.996,
            "noise6_local": 0.600,
            "noise6_move_hits": 14.3,
            "noise6_move_cases": 168,
            "ood_local": None,
            "swap_up_remote": 0.253,
            "swap_remote_local": 0.255,
        },
        "runs": runs,
        "summary": summary,
    }
    staged = output.with_suffix(".tmp")
    staged.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    staged.replace(output)
    print_summary(summary)
    print(f"\nWrote {output}")


if __name__ == "__main__":
    main()
