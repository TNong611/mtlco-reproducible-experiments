"""Measure gradient stability of cross-layer control on a CPU tracking task."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import platform
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class Case:
    name: str
    feedback_gain: float
    backprop_steps: int
    clip_norm: float | None = None


class Controller(nn.Module):
    def __init__(self, init_std: float) -> None:
        super().__init__()
        self.upper = nn.Linear(3, 8)
        self.lower = nn.Linear(8, 8)
        self.readout = nn.Linear(8, 1)
        with torch.no_grad():
            nn.init.normal_(self.upper.weight, std=init_std)
            self.upper.bias.zero_()
            self.lower.weight.copy_(0.92 * torch.eye(8))
            self.lower.bias.zero_()
            nn.init.normal_(self.readout.weight, std=0.25)
            self.readout.bias.zero_()

    def rollout(self, reference: Tensor, case: Case) -> Tensor:
        batch, episode = reference.shape
        position = reference.new_zeros(batch)
        feedback = reference.new_zeros(batch, 8)
        previous_target = reference[:, 0]
        positions = []
        for step in range(episode):
            target = reference[:, step]
            # The plant is an external system. Its sensed state carries no autograd history.
            observed_position = position.detach()
            observation = torch.stack((target, target - previous_target, observed_position), dim=-1)
            control = self.upper(observation)
            if case.feedback_gain:
                if step % case.backprop_steps == 0:
                    feedback = feedback.detach()
                control = control + case.feedback_gain * feedback
            feedback = torch.tanh(self.lower(control))
            action = torch.tanh(self.readout(feedback).squeeze(-1))
            position = 0.75 * observed_position + 0.25 * action
            positions.append(position)
            previous_target = target
        return torch.stack(positions, dim=-1)


def make_reference(generator: torch.Generator, batch: int, episode: int) -> Tensor:
    timeline = torch.arange(episode) / episode
    amplitude = 0.20 + 0.20 * torch.rand(batch, 1, generator=generator)
    frequency = 0.70 + 0.65 * torch.rand(batch, 1, generator=generator)
    phase = 2.0 * torch.pi * torch.rand(batch, 1, generator=generator)
    second_phase = 2.0 * torch.pi * torch.rand(batch, 1, generator=generator)
    return amplitude * torch.sin(2.0 * torch.pi * frequency * timeline + phase) + (
        0.07 * torch.sin(4.0 * torch.pi * frequency * timeline + second_phase)
    )


def grad_norm(parameters: list[nn.Parameter]) -> float:
    squared_norms = [p.grad.detach().double().square().sum() for p in parameters if p.grad is not None]
    return float(torch.stack(squared_norms).sum().sqrt()) if squared_norms else 0.0


def describe(values: list[float]) -> dict:
    finite = sorted(value for value in values if math.isfinite(value))
    rank_95 = math.ceil(0.95 * len(finite)) - 1
    return {
        "first": values[0] if values and math.isfinite(values[0]) else None,
        "median_finite": statistics.median(finite) if finite else None,
        "p95_finite": finite[rank_95] if finite else None,
        "max_finite": finite[-1] if finite else None,
        "steps_gt_10": sum(value > 10 for value in finite),
        "steps_gt_100": sum(value > 100 for value in finite),
        "nonfinite_or_missing_steps": len(values) - len(finite),
    }


def held_out_metrics(model: Controller, case: Case, reference: Tensor) -> dict:
    with torch.no_grad():
        position = model.rollout(reference, case)
        final_error = position[:, -1] - reference[:, -1]
        rmse = (position - reference).square().mean().sqrt().item()
        final_rmse = final_error.square().mean().sqrt().item()
    return {
        "position_rmse": rmse if math.isfinite(rmse) else None,
        "last_step_rmse": final_rmse if math.isfinite(final_rmse) else None,
    }


def train(seed: int, init_std: float, case: Case, args: argparse.Namespace) -> dict:
    torch.manual_seed(seed)
    model = Controller(init_std)
    upper_parameters = list(model.upper.parameters())
    lower_parameters = list(model.lower.parameters()) + list(model.readout.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    batches = torch.Generator().manual_seed(10_000 + seed)
    evaluation = torch.Generator().manual_seed(20_000 + seed)
    held_out_reference = make_reference(evaluation, 256, args.episode)
    checkpoints = {0: held_out_metrics(model, case, held_out_reference)}
    checkpoint_steps = {max(1, args.steps // 4), max(1, args.steps // 2), args.steps}
    norms = {"global": [], "upper": [], "lower": [], "applied_global": []}
    skipped_steps = 0
    clipped_steps = 0

    for step in range(1, args.steps + 1):
        reference = make_reference(batches, args.batch, args.episode)
        optimizer.zero_grad(set_to_none=True)
        output = model.rollout(reference, case)
        loss = (output - reference).square().mean()
        if torch.isfinite(loss):
            loss.backward()
            upper = grad_norm(upper_parameters)
            lower = grad_norm(lower_parameters)
        else:
            upper = lower = math.nan
        raw = math.hypot(upper, lower)
        norms["upper"].append(upper)
        norms["lower"].append(lower)
        norms["global"].append(raw)
        applied = raw
        if math.isfinite(raw):
            if case.clip_norm is not None and raw > case.clip_norm:
                nn.utils.clip_grad_norm_(model.parameters(), case.clip_norm)
                clipped_steps += 1
                applied = grad_norm(upper_parameters + lower_parameters)
            optimizer.step()
        else:
            skipped_steps += 1
        norms["applied_global"].append(applied)
        if step in checkpoint_steps:
            checkpoints[step] = held_out_metrics(model, case, held_out_reference)

    return {
        "seed": seed,
        "skipped_optimizer_steps": skipped_steps,
        "clipped_optimizer_steps": clipped_steps,
        "grad_l2": {name: describe(values) for name, values in norms.items()},
        "held_out": checkpoints,
    }


def median_finite(values: list[float | None]) -> float | None:
    finite = [value for value in values if value is not None]
    return statistics.median(finite) if finite else None


def summarize(runs: list[dict], final_step: int) -> dict:
    first_norms = [run["grad_l2"]["global"]["first"] for run in runs]
    peak_norms = [run["grad_l2"]["global"]["max_finite"] for run in runs]
    return {
        "total_optimizer_steps_attempted": len(runs) * final_step,
        "median_first_raw_grad_l2": median_finite(first_norms),
        "median_peak_raw_grad_l2": median_finite(peak_norms),
        "median_p95_raw_grad_l2": median_finite(
            [run["grad_l2"]["global"]["p95_finite"] for run in runs]
        ),
        "largest_raw_grad_l2": max((value for value in peak_norms if value is not None), default=None),
        "largest_applied_grad_l2": max(
            (value for run in runs if (value := run["grad_l2"]["applied_global"]["max_finite"]) is not None),
            default=None,
        ),
        "raw_steps_gt_10": sum(run["grad_l2"]["global"]["steps_gt_10"] for run in runs),
        "raw_steps_gt_100": sum(run["grad_l2"]["global"]["steps_gt_100"] for run in runs),
        "nonfinite_or_missing_raw_steps": sum(
            run["grad_l2"]["global"]["nonfinite_or_missing_steps"] for run in runs
        ),
        "median_initial_held_out_position_rmse": median_finite(
            [run["held_out"][0]["position_rmse"] for run in runs]
        ),
        "median_final_held_out_position_rmse": median_finite(
            [run["held_out"][final_step]["position_rmse"] for run in runs]
        ),
        "clipped_steps": sum(run["clipped_optimizer_steps"] for run in runs),
        "skipped_steps": sum(run["skipped_optimizer_steps"] for run in runs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--episode", type=int, default=32)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 41, 53, 67])
    parser.add_argument("--threads", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("control_gradient_results.json"))
    args = parser.parse_args()
    if args.steps < 1 or args.episode < 4 or args.batch < 1:
        parser.error("steps and batch must be positive and episode must be at least 4")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_default_dtype(torch.float32)
    start = time.perf_counter()
    result = {
        "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "platform": platform.platform(),
        "device": "cpu",
        "dtype": "float32",
        "config": {
            "threads": args.threads,
            "seeds": args.seeds,
            "updates_per_seed": args.steps,
            "episode_steps": args.episode,
            "batch_size": args.batch,
            "held_out_episodes_per_seed": 256,
            "adam_lr": 0.003,
            "raw_global_l2_thresholds_strict_gt": [10, 100],
            "lower_initial_feedback_jacobian_scale_at_zero": 0.92,
            "readout_initial_weight_std": 0.25,
            "plant_old_position_coefficient": 0.75,
            "plant_action_coefficient": 0.25,
        },
        "notes": {
            "scope": "Synthetic bounded tracking task with an unrolled differentiable upper-to-lower control path and optional lower-to-upper feedback.",
            "lower_feedback": "The lower layer outputs a tanh-bounded 8d signal and reads it out to a scalar tanh-bounded action.",
            "plant": "The observation is detached each timestep. The current action gets a local plant gradient and the lower-to-upper feedback is the only temporal autograd path.",
            "truncation": "Detach the lower feedback tensor every N steps while keeping its forward value.",
            "pairing": "Initialize the same model and generate the same per-step training batches and held-out episodes for each matching seed.",
            "norms": "Global, upper and lower are measured before clipping. Applied global is measured after optional clipping and before Adam transformation. Thresholds 10 and 100 are reporting cutoffs for this experiment.",
        },
        "initializations": {},
    }
    cases = (
        Case("one_way", 0.0, args.episode),
        Case("nominal_short", 0.55, 4),
        Case("nominal_full", 0.55, args.episode),
        Case("stress_short", 1.55, 4),
        Case("stress_full", 1.55, args.episode),
        Case("stress_full_clip", 1.55, args.episode, 1.0),
    )
    for initialization, init_std in (("zero_upper", 0.0), ("small_random_upper", 0.0005)):
        data = {"upper_weight_std": init_std, "cases": {}}
        result["initializations"][initialization] = data
        for case in cases:
            runs = [train(seed, init_std, case, args) for seed in args.seeds]
            summary = summarize(runs, args.steps)
            data["cases"][case.name] = {
                "feedback_gain": case.feedback_gain,
                "backprop_steps": case.backprop_steps,
                "clip_norm": case.clip_norm,
                "summary": summary,
                "runs": runs,
            }
            print(f"{initialization} {case.name} {json.dumps(summary)}", flush=True)
    result["wall_seconds"] = time.perf_counter() - start
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
