"""Spatial front-end and conditioned-readout experiment for the V2.2 visual bridge.

The earlier four-layer bridge (84,874 parameters) transmitted 20 visual vectors
but still scored 24.51% on the plus-versus-cross relative-position task and
31.36% on the colour-localization task.  The sender had no explicit coordinate
binding, and the receiver pooled every visual token without knowing which
question was being asked.  This script tests the two changes separately from
the compression step:

* CoordConv: two normalized coordinate planes are appended to every input;
* a fixed 2-D sinusoidal position code is added to the 16 grid tokens before
  the sending Transformer;
* the receiver reads the K transmitted tokens with a task/colour-conditioned
  cross-attention query instead of an unconditional global pool;
* digits, relative position and colour localization are trained 1:1:1.

Each K is trained as an independent model with the same architecture and the
same 20-epoch budget.  The prefix K = 20, 8, 4, 2, 1 selects the first K slots
in the fixed 4 summary + 16 grid order, so the payload is K * 48 * 2 bytes at
FP16.

Run:
    py -3.14 vision_spatial_experiment.py --counts 20,8,4,2,1 --seeds 101,202,303
    py -3.14 vision_spatial_experiment.py --ablation no_coord --counts 20
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from vision_bridge_experiment import (
    DataSet,
    GRID,
    SEEDS,
    WIDTH,
    load_spatial_task,
    load_uci_digits,
)
from vision_location_experiment import build_splits


ROOT = Path(__file__).resolve().parent
SUMMARY_COUNT = 4
FULL_COUNT = GRID**2 + SUMMARY_COUNT
DEFAULT_COUNTS = (20, 8, 4, 2, 1)
DEFAULT_SEEDS = SEEDS
EPOCHS = 20
BATCH = 64
LOCATION_BATCH_IMAGES = 32
PARAMETER_CEILING = 95_000


# ---------------------------------------------------------------------------
# Data containers


@dataclass(frozen=True)
class TaskSplit:
    images: torch.Tensor
    labels: torch.Tensor


@dataclass(frozen=True)
class LocationSplit:
    images: torch.Tensor  # (N, 3, 24, 24), RGB only; the query is separate
    red: torch.Tensor     # (N,) target cell of the red patch
    blue: torch.Tensor    # (N,) target cell of the blue patch


def location_splits(device: torch.device) -> dict[str, LocationSplit]:
    """Reuse the v5 colour-localization fixtures without a selector channel.

    ``build_splits`` stores two rows per image (selector = red, then blue).
    The selector channel is deliberately dropped: the receiver receives the
    colour query as an embedding instead, so the sender cannot see it.
    """
    data = build_splits(device)
    result = {}
    for name in ("train", "validation", "test"):
        images, labels = getattr(data, name)
        assert len(images) % 2 == 0
        assert torch.equal(images[0::2, :3], images[1::2, :3])
        result[name] = LocationSplit(
            images[0::2, :3].contiguous(),
            labels[0::2].contiguous(),
            labels[1::2].contiguous(),
        )
    assert len(result["test"].images) == 768
    assert len(result["test"].red) + len(result["test"].blue) == 1536
    return result


def task_splits(dataset: DataSet) -> dict[str, TaskSplit]:
    return {
        "train": TaskSplit(*dataset.train),
        "validation": TaskSplit(*dataset.validation),
        "test": TaskSplit(*dataset.test),
    }


# ---------------------------------------------------------------------------
# CoordConv and fixed 2-D position encoding


def canonical_rgb(image: torch.Tensor) -> torch.Tensor:
    """Give every task the same three input planes; grayscale is replicated."""
    if image.shape[1] == 1:
        return image.repeat(1, 3, 1, 1)
    return image


def with_coordinates(image: torch.Tensor) -> torch.Tensor:
    """Append x, y in [-1, 1] (CoordConv)."""
    n, _, h, w = image.shape
    x = torch.linspace(-1.0, 1.0, w, device=image.device, dtype=image.dtype)
    y = torch.linspace(-1.0, 1.0, h, device=image.device, dtype=image.dtype)
    x = x.view(1, 1, 1, w).expand(n, 1, h, w)
    y = y.view(1, 1, h, 1).expand(n, 1, h, w)
    return torch.cat((image, x, y), dim=1)


def fixed_2d_pe(grid: int, width: int) -> torch.Tensor:
    """Row-major fixed sin/cos code; the 48 dims split into x and y halves."""
    assert width % 4 == 0
    half = width // 2
    frequencies = torch.exp(
        torch.arange(0, half, 2, dtype=torch.float32) * (-math.log(10000.0) / half)
    )
    pe = torch.zeros(grid * grid, width)
    rows = torch.arange(grid * grid) // grid
    cols = torch.arange(grid * grid) % grid
    for axis, coordinates in ((0, rows), (1, cols)):
        angles = coordinates.float()[:, None] * frequencies[None, :]
        values = torch.zeros(grid * grid, half)
        values[:, 0::2] = torch.sin(angles)
        values[:, 1::2] = torch.cos(angles)
        pe[:, axis * half:(axis + 1) * half] = values
    return pe


# ---------------------------------------------------------------------------
# Model


class SpatialVisionModel(nn.Module):
    """Shared sender + task/colour-conditioned receiver.

    ``bridge_tokens`` is the number of leading slots actually put on the wire.
    The sender always computes the full 4 summary + 16 grid sequence; the
    receiver's cross-attention sees only the selected prefix.  This keeps the
    K sweep nested and makes the payload accounting exact.
    """

    def __init__(
        self,
        bridge_tokens: int,
        *,
        use_coord: bool = True,
        use_pe: bool = True,
        use_query: bool = True,
        use_cross: bool = True,
        receiver: str = "cross",
        global_residual: bool = False,
        use_digit_aux: bool = False,
    ):
        super().__init__()
        assert 1 <= bridge_tokens <= FULL_COUNT
        assert receiver in ("cross", "hybrid")
        self.bridge_tokens = bridge_tokens
        self.use_coord = use_coord
        self.use_pe = use_pe
        self.use_query = use_query
        self.use_cross = use_cross
        self.receiver = receiver
        self.global_residual = global_residual

        input_channels = 5 if use_coord else 3
        self.cnn = nn.Sequential(
            nn.Conv2d(input_channels, 16, 3, padding=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, WIDTH, 3, stride=2, padding=1),
            nn.GroupNorm(4, WIDTH),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((GRID, GRID)),
        )
        self.summary = nn.Parameter(torch.randn(SUMMARY_COUNT, WIDTH) * 0.03)
        self.positions = nn.Parameter(torch.randn(FULL_COUNT, WIDTH) * 0.03)
        self.register_buffer("position_code", fixed_2d_pe(GRID, WIDTH), persistent=False)

        def stack(count: int) -> nn.Sequential:
            return nn.Sequential(
                *(
                    nn.TransformerEncoderLayer(
                        WIDTH,
                        4,
                        dim_feedforward=2 * WIDTH,
                        dropout=0.0,
                        activation="gelu",
                        batch_first=True,
                        norm_first=True,
                    )
                    for _ in range(count)
                )
            )

        self.lower = stack(2)
        self.readout = nn.Parameter(torch.randn(1, WIDTH) * 0.03)
        if use_query:
            self.task_embedding = nn.Embedding(3, WIDTH)
            self.query_embedding = nn.Embedding(3, WIDTH)
        else:
            self.task_embedding = None
            self.query_embedding = None

        if use_cross:
            if receiver == "hybrid":
                # One self-attention pass lets the received tokens exchange
                # information (the old upper's useful part); one cross-attention
                # pass then reads them through the task/colour query.
                self.self_attn = nn.TransformerEncoderLayer(
                    WIDTH,
                    4,
                    dim_feedforward=2 * WIDTH,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.cross = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
                self.cross_norm = nn.LayerNorm(WIDTH)
                self.cross_ffn = nn.Sequential(
                    nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH)
                )
                self.cross_ffn_norm = nn.LayerNorm(WIDTH)
                self.cross1 = None
                self.cross2 = None
                self.norm1 = None
                self.norm2 = None
                self.norm3 = None
                self.norm4 = None
                self.ffn1 = None
                self.ffn2 = None
            else:
                self.self_attn = None
                self.cross = None
                self.cross_norm = None
                self.cross_ffn = None
                self.cross_ffn_norm = None
                self.cross1 = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
                self.cross2 = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
                self.norm1 = nn.LayerNorm(WIDTH)
                self.norm2 = nn.LayerNorm(WIDTH)
                self.norm3 = nn.LayerNorm(WIDTH)
                self.norm4 = nn.LayerNorm(WIDTH)
                self.ffn1 = nn.Sequential(
                    nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH)
                )
                self.ffn2 = nn.Sequential(
                    nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH)
                )
        else:
            self.self_attn = None
            self.cross = None
            self.cross_norm = None
            self.cross_ffn = None
            self.cross_ffn_norm = None
            self.cross1 = None
            self.cross2 = None
            self.norm1 = None
            self.norm2 = None
            self.norm3 = None
            self.norm4 = None
            self.ffn1 = None
            self.ffn2 = None
        self.output_norm = nn.LayerNorm(WIDTH)
        self.digits_head = nn.Linear(WIDTH, 10)
        self.spatial_head = nn.Linear(WIDTH, 4)
        self.location_head = nn.Linear(WIDTH, GRID**2)
        self.digit_aux = (
            nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 10))
            if use_digit_aux
            else None
        )

    def forward(
        self,
        image: torch.Tensor,
        task_id: int,
        query: torch.Tensor | None = None,
        quantize_wire: bool = False,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        image = canonical_rgb(image)
        if self.use_coord:
            image = with_coordinates(image)
        grid = self.cnn(image).flatten(2).transpose(1, 2)
        if self.use_pe:
            grid = grid + self.position_code
        joined = torch.cat(
            (self.summary.expand(len(grid), -1, -1), grid), dim=1
        ) + self.positions
        visual = self.lower(joined)
        wire = visual[:, : self.bridge_tokens]
        if quantize_wire:
            wire = wire.to(torch.float16).to(torch.float32)

        if self.use_query:
            if query is None:
                # Slot 2 is the generic (non-colour) query used by digits and
                # relative position.  Slots 0/1 are the red/blue questions.
                query = torch.full(
                    (len(image),), 2, dtype=torch.long, device=image.device
                )
            task = torch.full((len(image),), task_id, dtype=torch.long, device=image.device)
            base = self.task_embedding(task).unsqueeze(1) + self.readout.unsqueeze(1)
            slots = self.query_embedding.weight.unsqueeze(0).expand(len(image), -1, -1)
            readout = base + slots
        else:
            readout = self.readout.expand(len(image), -1)

        if self.use_cross:
            if readout.dim() == 2:
                readout = readout.unsqueeze(1)
            if self.receiver == "hybrid":
                tokens = torch.cat((readout, wire), dim=1)
                tokens = self.self_attn(tokens)
                query_token = tokens[:, : readout.shape[1]]
                wire_updated = tokens[:, readout.shape[1]:]
                context, _ = self.cross(
                    self.cross_norm(query_token),
                    wire_updated,
                    wire_updated,
                    need_weights=False,
                )
                hidden = query_token + context
                hidden = hidden + self.cross_ffn(self.cross_ffn_norm(hidden))
            else:
                hidden = readout
                context, _ = self.cross1(
                    self.norm1(hidden), wire, wire, need_weights=False
                )
                hidden = hidden + context
                hidden = hidden + self.ffn1(self.norm2(hidden))
                context, _ = self.cross2(
                    self.norm3(hidden), wire, wire, need_weights=False
                )
                hidden = hidden + context
                hidden = hidden + self.ffn2(self.norm4(hidden))
            if self.global_residual:
                # A parameter-free skip from the received tokens.  It gives the
                # digit head the same global view the old upper's readout token
                # had, without replacing the conditioned cross-attention.
                hidden = hidden + wire.mean(dim=1, keepdim=True)
            if hidden.shape[1] > 1:
                # Select the question that was actually asked.  The unused
                # slots still receive gradient through their own queries but
                # do not affect this sample's readout.
                hidden = hidden[torch.arange(len(image)), query]
        else:
            hidden = readout + wire.mean(dim=1).unsqueeze(1)
            if self.use_query:
                hidden = hidden[torch.arange(len(image)), query]
            else:
                hidden = hidden.squeeze(1)

        if hidden.dim() == 3 and hidden.shape[1] == 1:
            hidden = hidden.squeeze(1)
        hidden = self.output_norm(hidden)
        if task_id == 0:
            logits = self.digits_head(hidden)
        elif task_id == 1:
            logits = self.spatial_head(hidden)
        elif task_id == 2:
            logits = self.location_head(hidden)
        else:
            raise ValueError(f"unknown task id {task_id}")
        if return_aux:
            assert self.digit_aux is not None and task_id == 0
            # Training-only supervisor on the sender's summary slots.
            return logits, self.digit_aux(visual[:, :SUMMARY_COUNT].mean(dim=1))
        return logits


# ---------------------------------------------------------------------------
# Training / evaluation


def batch_indices(permutation: torch.Tensor, start: int, count: int) -> torch.Tensor:
    return permutation[torch.arange(start, start + count) % len(permutation)]


@torch.no_grad()
def evaluate_task(
    model: SpatialVisionModel,
    split: TaskSplit,
    task_id: int,
    device: torch.device,
    quantize_wire: bool = False,
) -> dict:
    model.eval()
    predictions = []
    for batch in split.images.split(192):
        batch = batch.to(device)
        predictions.append(
            model(batch, task_id, quantize_wire=quantize_wire).argmax(dim=1)
        )
    predictions = torch.cat(predictions)
    correct = int((predictions == split.labels).sum())
    return {"correct": correct, "n": len(split.labels), "predictions": predictions.tolist()}


@torch.no_grad()
def evaluate_location(
    model: SpatialVisionModel,
    split: LocationSplit,
    device: torch.device,
    quantize_wire: bool = False,
) -> dict:
    model.eval()
    count = len(split.images)
    images = split.images.repeat_interleave(2, dim=0)
    query = torch.tensor([0, 1], dtype=torch.long, device=device).repeat(count)
    labels = torch.stack((split.red, split.blue), dim=1).flatten()
    predictions = []
    for start in range(0, len(images), 192):
        predictions.append(
            model(
                images[start:start + 192],
                2,
                query[start:start + 192],
                quantize_wire=quantize_wire,
            ).argmax(dim=1)
        )
    predictions = torch.cat(predictions)
    correct = int((predictions == labels).sum())
    both = int(
        (predictions.reshape(count, 2) == labels.reshape(count, 2)).all(dim=1).sum()
    )
    return {
        "correct": correct,
        "n": len(labels),
        "both_correct": both,
        "images": count,
        "predictions": predictions.tolist(),
    }


def validation_score(
    model: SpatialVisionModel,
    data: dict,
    device: torch.device,
) -> tuple[float, dict]:
    digits = evaluate_task(model, data["digits"]["validation"], 0, device)
    spatial = evaluate_task(model, data["spatial"]["validation"], 1, device)
    location = evaluate_location(model, data["location"]["validation"], device)
    score = (
        digits["correct"] / digits["n"]
        + spatial["correct"] / spatial["n"]
        + location["correct"] / location["n"]
        + location["both_correct"] / location["images"]
    )
    return score, {"digits": digits, "spatial": spatial, "location": location}


def train_one(
    data: dict,
    bridge_tokens: int,
    seed: int,
    epochs: int,
    device: torch.device,
    ablation: str,
    receiver: str,
    global_residual: bool,
    digit_aux_weight: float,
) -> dict:
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = SpatialVisionModel(
        bridge_tokens,
        use_coord=ablation != "no_coord",
        use_pe=ablation != "no_pe",
        use_query=ablation != "no_query",
        use_cross=ablation != "no_cross",
        receiver=receiver,
        global_residual=global_residual,
        use_digit_aux=digit_aux_weight > 0,
    ).to(device)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    assert parameters <= PARAMETER_CEILING, (ablation, parameters)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    digits = data["digits"]["train"]
    spatial = data["spatial"]["train"]
    location = data["location"]["train"]
    steps = math.ceil(len(digits.labels) / BATCH)
    best_score, best_epoch, best_weights = -1.0, 0, None
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        decay = (1 + math.cos(math.pi * (epoch - 1) / epochs)) / 2
        optimizer.param_groups[0]["lr"] = 0.002 * (0.2 + 0.8 * decay)
        digit_order = torch.randperm(len(digits.labels), generator=generator)
        spatial_order = torch.randperm(len(spatial.labels), generator=generator)
        location_order = torch.randperm(len(location.images), generator=generator)
        for step in range(steps):
            digit_index = batch_indices(digit_order, step * BATCH, BATCH).to(device)
            spatial_index = batch_indices(spatial_order, step * BATCH, BATCH).to(device)
            location_index = batch_indices(
                location_order, step * LOCATION_BATCH_IMAGES, LOCATION_BATCH_IMAGES
            ).to(device)
            if digit_aux_weight > 0:
                digit_logits, digit_aux = model(
                    digits.images[digit_index], 0, return_aux=True
                )
                loss = F.cross_entropy(
                    digit_logits, digits.labels[digit_index]
                ) + digit_aux_weight * F.cross_entropy(
                    digit_aux, digits.labels[digit_index]
                )
            else:
                loss = F.cross_entropy(
                    model(digits.images[digit_index], 0), digits.labels[digit_index]
                )
            loss = loss + F.cross_entropy(
                model(spatial.images[spatial_index], 1), spatial.labels[spatial_index]
            )
            location_images = location.images[location_index].repeat_interleave(2, dim=0)
            location_query = torch.tensor(
                [0, 1], dtype=torch.long, device=device
            ).repeat(LOCATION_BATCH_IMAGES)
            location_labels = torch.stack(
                (location.red[location_index], location.blue[location_index]), dim=1
            ).flatten()
            loss = loss + F.cross_entropy(
                model(location_images, 2, location_query), location_labels
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        score, validation = validation_score(model, data, device)
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_weights = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }
    assert best_weights is not None
    model.load_state_dict(best_weights)
    tests = {
        "digits": evaluate_task(model, data["digits"]["test"], 0, device),
        "spatial": evaluate_task(model, data["spatial"]["test"], 1, device),
        "location": evaluate_location(model, data["location"]["test"], device),
    }
    fp16 = {
        "digits": evaluate_task(model, data["digits"]["test"], 0, device, True),
        "spatial": evaluate_task(model, data["spatial"]["test"], 1, device, True),
        "location": evaluate_location(model, data["location"]["test"], device, True),
    }
    print(
        f"K={bridge_tokens:2d} seed={seed} epoch={best_epoch:2d} "
        f"digits={tests['digits']['correct']}/{tests['digits']['n']} "
        f"spatial={tests['spatial']['correct']}/{tests['spatial']['n']} "
        f"loc={tests['location']['correct']}/{tests['location']['n']} "
        f"both={tests['location']['both_correct']}/{tests['location']['images']}",
        flush=True,
    )
    return {
        "bridge_tokens": bridge_tokens,
        "seed": seed,
        "ablation": ablation,
        "receiver": receiver,
        "global_residual": global_residual,
        "digit_aux_weight": digit_aux_weight,
        "trainable_parameters": parameters,
        "fp16_payload_bytes": bridge_tokens * WIDTH * 2,
        "selected_epoch": best_epoch,
        "validation_score": best_score,
        "validation": validation,
        "test": tests,
        "fp16_test": fp16,
        "seconds": time.perf_counter() - start,
    }


def aggregate(runs: list[dict], counts: tuple[int, ...]) -> list[dict]:
    summary = []
    for count in counts:
        group = [run for run in runs if run["bridge_tokens"] == count]
        if not group:
            continue
        entry = {"bridge_tokens": count, "seeds": [run["seed"] for run in group]}
        for task in ("digits", "spatial", "location"):
            entry[f"{task}_correct"] = [
                run["test"][task]["correct"] for run in group
            ]
            entry[f"{task}_n"] = group[0]["test"][task]["n"]
        entry["both_correct"] = [run["test"]["location"]["both_correct"] for run in group]
        entry["both_images"] = group[0]["test"]["location"]["images"]
        entry["digits_fp16_correct"] = [
            run["fp16_test"]["digits"]["correct"] for run in group
        ]
        entry["location_fp16_correct"] = [
            run["fp16_test"]["location"]["correct"] for run in group
        ]
        for task in ("digits", "spatial", "location"):
            values = [value / entry[f"{task}_n"] for value in entry[f"{task}_correct"]]
            entry[f"{task}_mean"] = sum(values) / len(values)
            entry[f"{task}_min"] = min(values)
            entry[f"{task}_max"] = max(values)
        both_values = [value / entry["both_images"] for value in entry["both_correct"]]
        entry["both_mean"] = sum(both_values) / len(both_values)
        entry["both_min"] = min(both_values)
        entry["both_max"] = max(both_values)
        summary.append(entry)
    return summary


def print_summary(summary: list[dict]) -> None:
    print("\nK   bytes  digits        spatial       location      both colours")
    for entry in summary:
        print(
            f"{entry['bridge_tokens']:2d}  {entry['bridge_tokens'] * WIDTH * 2:5d}  "
            f"{100 * entry['digits_mean']:6.2f}%      "
            f"{100 * entry['spatial_mean']:6.2f}%      "
            f"{100 * entry['location_mean']:6.2f}%      "
            f"{100 * entry['both_mean']:6.2f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", default=",".join(map(str, DEFAULT_COUNTS)))
    parser.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument(
        "--ablation",
        choices=("full", "no_coord", "no_pe", "no_query", "no_cross"),
        default="full",
    )
    parser.add_argument("--receiver", choices=("cross", "hybrid"), default="hybrid")
    parser.add_argument("--global-residual", action="store_true")
    parser.add_argument("--digit-aux-weight", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--check-params", action="store_true")
    args = parser.parse_args()
    counts = tuple(int(value) for value in args.counts.split(",") if value)
    seeds = tuple(int(value) for value in args.seeds.split(",") if value)
    if args.epochs < 1:
        parser.error("epochs must be positive")
    if not counts or min(counts) < 1 or max(counts) > FULL_COUNT:
        parser.error(f"counts must be in 1..{FULL_COUNT}")
    if args.digit_aux_weight < 0:
        parser.error("digit-aux-weight must be non-negative")
    if args.check_params:
        for count in counts:
            model = SpatialVisionModel(
                count,
                receiver=args.receiver,
                global_residual=args.global_residual,
                use_digit_aux=args.digit_aux_weight > 0,
            )
            parameters = sum(parameter.numel() for parameter in model.parameters())
            print(f"K={count:2d} receiver={args.receiver} parameters={parameters}")
            assert parameters <= PARAMETER_CEILING
        return
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires CUDA on the RTX 5060 host.")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")

    digits = load_uci_digits(device)
    spatial = load_spatial_task(device)
    location = location_splits(device)
    data = {
        "digits": task_splits(digits),
        "spatial": task_splits(spatial),
        "location": {
            "train": location["train"],
            "validation": location["validation"],
            "test": location["test"],
        },
    }
    assert len(data["digits"]["train"].labels) == 3364
    assert len(data["spatial"]["train"].labels) == 2496
    assert len(data["location"]["train"].images) == 1760
    assert len(data["digits"]["test"].labels) == 1797
    assert len(data["spatial"]["test"].labels) == 960
    assert len(data["location"]["test"].images) == 768

    runs = [
        train_one(
            data,
            count,
            seed,
            args.epochs,
            device,
            args.ablation,
            args.receiver,
            args.global_residual,
            args.digit_aux_weight,
        )
        for count in counts
        for seed in seeds
    ]
    summary = aggregate(runs, counts)
    output = args.output
    if output is None:
        output = (
            ROOT / "vision_spatial_results.json"
            if args.ablation == "full"
            else ROOT / f"vision_spatial_ablation_{args.ablation}.json"
        )
    result = {
        "protocol": (
            "Each K is an independently trained model. The sender uses CoordConv "
            "(x,y in [-1,1]) and a fixed 2-D sinusoidal code on the 16 grid tokens. "
            "The receiver reads the first K of 4 summary + 16 grid slots with a "
            "task/colour-conditioned cross-attention query. Digits, relative "
            "position and colour localization are mixed 1:1:1 by supervised query; "
            "the 20-epoch cosine budget and 48-dim FP16 wire match the v5 table 8/8B. "
            f"Receiver readout: {args.receiver}. "
            f"Global residual: {args.global_residual}; "
            f"digit auxiliary weight: {args.digit_aux_weight}."
        ),
        "ablation": args.ablation,
        "receiver": args.receiver,
        "global_residual": args.global_residual,
        "digit_aux_weight": args.digit_aux_weight,
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "epochs": args.epochs,
        "batch_images": {"digits": BATCH, "spatial": BATCH, "location": LOCATION_BATCH_IMAGES},
        "batch_queries": {"digits": BATCH, "spatial": BATCH, "location": 2 * LOCATION_BATCH_IMAGES},
        "seeds": list(seeds),
        "counts": list(counts),
        "grid_tokens": GRID**2,
        "summary_tokens": SUMMARY_COUNT,
        "width": WIDTH,
        "parameter_ceiling": PARAMETER_CEILING,
        "datasets": {
            "digits": {
                **digits.metadata,
                "train_n": len(data["digits"]["train"].labels),
                "validation_n": len(data["digits"]["validation"].labels),
                "test_n": len(data["digits"]["test"].labels),
            },
            "spatial": {
                **spatial.metadata,
                "train_n": len(data["spatial"]["train"].labels),
                "validation_n": len(data["spatial"]["validation"].labels),
                "test_n": len(data["spatial"]["test"].labels),
            },
            "location": {
                "source": "vision_location_experiment.build_splits",
                "train_images": len(data["location"]["train"].images),
                "validation_images": len(data["location"]["validation"].images),
                "test_images": len(data["location"]["test"].images),
                "train_queries": 2 * len(data["location"]["train"].images),
                "validation_queries": 2 * len(data["location"]["validation"].images),
                "test_queries": 2 * len(data["location"]["test"].images),
            },
        },
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "base_script_sha256": {
            "vision_bridge_experiment.py": hashlib.sha256(
                (ROOT / "vision_bridge_experiment.py").read_bytes()
            ).hexdigest(),
            "vision_location_experiment.py": hashlib.sha256(
                (ROOT / "vision_location_experiment.py").read_bytes()
            ).hexdigest(),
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
