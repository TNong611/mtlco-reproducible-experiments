"""Probe feedback gain and training coverage on a two-gate closure task.

Each configuration fits fresh heads using the same frozen RWKV checkpoint.
The gain scales feedback into RWKV. The optional closure fixtures expand the
training set, and mixed evaluation varies which gate closes. Mixed fixtures
always have exactly one closed gate, so a policy can also infer the hidden
state from the visible gate.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

# Must precede any torch import; see rwkv_chain_ablation for the reason.
os.environ["PYTORCH_JIT"] = "0"

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import rwkv_chain_ablation as base
import rwkv_hidden_flip_experiment as flip

FRAME_MS = base.FRAME_MS
FRAMES = base.FRAMES
MODES = base.MODES
ROOT = HERE


class GainCodec(base.SensorAndGoalCodec):
    """Same codebook and adapter as the original, except for the feedback gain."""

    def __init__(self, engine, feedback_gain):
        names = {
            "left": (" closed", " open", " hidden"),
            "right": (" blocked", " accessible", " unseen"),
            "wheel": (" wheel", " spin", " motor", " road", " axle", " dust", " speed"),
            "feedback": (" idle", " moving", " stuck"),
            "goal": (" left", " right"),
        }
        gain = {"left": 1.0, "right": 1.0, "wheel": 0.47, "feedback": feedback_gain, "goal": 0.32}
        weight = engine.model.z["emb.weight"]
        generator = torch.Generator().manual_seed(8142)
        self.codes, self.adapter = {}, {}
        for lane, labels in names.items():
            q, _ = torch.linalg.qr(torch.randn(base.CODE_WIDTH, len(labels), generator=generator))
            code = q.T.contiguous().to(weight.device)
            anchors = [engine.pipeline.encode(name) for name in labels]
            native = torch.stack([weight[ids].float().mean(0) for ids in anchors])
            native = native / native.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
            if lane == "wheel":
                native[0].zero_()
            self.codes[lane] = code
            self.adapter[lane] = (code.T @ native) * gain[lane]
        self.native_scale = float(weight[engine.pipeline.encode(" open")[0]].float().square().mean().sqrt())
        self.device = weight.device
        self.dtype = weight.dtype
        self.feedback_gain = feedback_gain


def collect(tracks, model, rwkv, codec, batch):
    paths = {mode: [] for mode in MODES}
    for block in base.chunks(tracks, batch):
        traces, _ = base.rollout_block(block, model, rwkv, codec)
        for mode in MODES:
            paths[mode].extend(traces[mode])
    return paths


def feedback_counts(runs, meta):
    """Count execution feedback inside each trajectory's occlusion window."""
    result = {}
    for mode in MODES:
        counts = {"moved": 0, "blocked": 0, "idle": 0}
        for run in runs:
            for trace, info in zip(run["traces"][mode], meta, strict=True):
                for value in trace["feedback"][info["occlude_from"]:info["reveal"]]:
                    counts[("idle", "moved", "blocked")[value]] += 1
        result[mode] = counts
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, default=base.grid.MODEL_PATH)
    cli.add_argument("--output", type=Path, default=None)
    cli.add_argument("--feedback-gain", type=float, default=0.24)
    cli.add_argument("--inject-change", type=int, default=0,
                     help="Extra training tracks whose occluded gate changes and never reveals.")
    cli.add_argument("--inject-mode", choices=("hidden", "mixed"), default="hidden",
                     help="'mixed' alternates which gate changes, penalising the HIDDEN-means-closed shortcut.")
    cli.add_argument("--test-mode", choices=("hidden", "mixed"), default="hidden",
                     help="'mixed' includes fixtures where the visible gate is the one that closed.")
    cli.add_argument("--repeat", type=int, default=96)
    cli.add_argument("--epochs", type=int, default=18)
    cli.add_argument("--batch", type=int, default=32)
    cli.add_argument("--quick", action="store_true")
    args = cli.parse_args()
    if args.output is None:
        tag = f"g{args.feedback_gain:g}_inj{args.inject_change}{args.inject_mode}_test{args.test_mode}"
        args.output = ROOT / f"rwkv_feedback_attribution_{tag}.json"
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("frozen RWKV-7 requires CUDA with BF16")
    torch.set_num_threads(4)
    started = time.perf_counter()

    train_tracks = base.make_tracks("train", 4 if not args.quick else 1, 51421)
    injected = []
    if args.inject_change:
        injected, _ = flip.build_fixtures("trainchange", args.inject_change, 77113, flip=True,
                                          reveal_mode="never", flip_gate_mode=args.inject_mode)
    train_tracks = train_tracks + injected
    validation_tracks = base.make_tracks("validation", 1, 74391)
    for group in (train_tracks, validation_tracks):
        base.verify_fixture(group)
    for track in injected:
        assert track.gate_masks[0] == 3
        assert sum(base.HIDDEN in r for r in track.readings) >= FRAMES - 7, track.key
    print(f"training tracks: {len(train_tracks)} ({len(injected)} injected, {args.inject_mode}); "
          f"feedback gain {args.feedback_gain}", flush=True)

    repeat = 8 if args.quick else args.repeat
    change_tracks, change_meta = flip.build_fixtures("change", repeat, 45017, flip=True,
                                                     reveal_mode="never", flip_gate_mode=args.test_mode)
    flip.verify_fixtures(change_tracks, change_meta)

    rwkv = base.FrozenRWKV(args.model)
    verified = rwkv.verify()
    codec = GainCodec(rwkv.engine, args.feedback_gain)
    train = tuple(x.to(rwkv.device) for x in base.training_rows(train_tracks, rwkv, codec, args.batch, 30511))
    validation = tuple(x.to(rwkv.device) for x in base.training_rows(validation_tracks, rwkv, codec, args.batch, 81240))
    fitted = [base.fit_heads(train, validation, rwkv, seed, args.epochs)
              for seed in (base.SEEDS[:1] if args.quick else base.SEEDS)]
    del train, validation
    torch.cuda.empty_cache()

    runs = []
    for model, checkpoint in fitted:
        runs.append({"fit": checkpoint, "traces": collect(change_tracks, model, rwkv, codec, args.batch)})
        print(f"change rollouts done, seed {checkpoint['seed']}", flush=True)
    accuracy, _, _ = base.aggregate(change_tracks, runs)

    def subset(indices):
        sub_tracks = [change_tracks[i] for i in indices]
        sub_runs = [{"fit": run["fit"],
                     "traces": {mode: [run["traces"][mode][i] for i in indices] for mode in MODES}}
                    for run in runs]
        return sub_tracks, sub_runs

    by_type = {}
    for label, predicate in (("occluded_gate_closed", lambda m: not m["shortcut_trap"]),
                             ("visible_gate_closed", lambda m: m["shortcut_trap"])):
        indices = [i for i, meta in enumerate(change_meta) if predicate(meta)]
        if not indices:
            continue
        sub_tracks, sub_runs = subset(indices)
        sub_accuracy, _, _ = base.aggregate(sub_tracks, sub_runs)
        by_type[label] = sub_accuracy["partial"]

    feedback_use = feedback_counts(runs, change_meta)

    result = {
        "ran_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "rwkv": rwkv.engine.identity,
        "verification": verified,
        "config": {
            "purpose": "Sensitivity to feedback gain and training coverage in closure fixtures.",
            "feedback_gain": args.feedback_gain,
            "injected_change_tracks": len(injected),
            "inject_mode": args.inject_mode,
            "test_mode": args.test_mode,
            "training_tracks": len(train_tracks),
            "validation_tracks": len(validation_tracks),
            "epochs": args.epochs,
            "head_seeds": [checkpoint["seed"] for _, checkpoint in fitted],
            "rollout": "One gate stays occluded; either that gate or the visible gate closes.",
            "tracks_per_condition": repeat,
            "scoring": "rwkv_chain_ablation.evaluate_track, partial bucket (exactly one gate hidden).",
        },
        "change_accuracy": accuracy,
        "accuracy_by_fixture_type": by_type,
        "feedback_seen_in_hidden_window": feedback_use,
        "runs": runs,
        "wall_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    partial = accuracy["partial"]
    print(json.dumps({"gain": args.feedback_gain, "injected": len(injected),
                      "retained": partial["retained"]["accuracy"],
                      "reset": partial["reset"]["accuracy"],
                      "gain_pp": partial.get("paired_gain_pp"),
                      "retained_invalid": partial["retained"]["invalid_attempt"],
                      "wall": round(result["wall_seconds"], 1)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
