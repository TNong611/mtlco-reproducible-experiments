"""Compare recurrent-state policies when an occluded gate closes.

Both policies share the frozen checkpoint and fitted heads for each seed.
Paired fixtures have the same sensor schedule and goal switches. They start
with two open gates and either keep both open or close the occluded one at
the start of occlusion. Each policy receives its own execution feedback.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import sys
import time

# Must precede any torch import: the local RWKV TorchScript kernels don't expose
# storage for vmap's tensors, and enabling JIT makes forward/forward_one_alt
# diverge. rwkv_chain_ablation sets this too, but only when it is imported first.
os.environ["PYTORCH_JIT"] = "0"

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import rwkv_chain_ablation as base

FRAME_MS = base.FRAME_MS
FRAMES = base.FRAMES
HIDDEN = base.HIDDEN
MODES = base.MODES
ROOT = HERE
CATEGORIES = ("correct", "unnecessary_wait", "feasible_alternate", "invalid_attempt")


def build_fixtures(split, repeat, seed, flip, reveal_mode="random", flip_gate_mode="hidden"):
    """Two open gates; the occluded gate closes unseen when `flip` is set.

    `reveal_mode="never"` keeps the changed gate permanently hidden, so the
    stale belief is never corrected by observation. The rng draw for the reveal
    frame still happens, which keeps fixtures identical across modes.

    `flip_gate_mode` decides which gate changes:
      "hidden"  the occluded gate closes -- the only cue is feedback;
      "other"   the visible gate closes -- a shortcut "HIDDEN means closed"
                would pick the wrong route, so this separates a learned revise
                policy from that shortcut;
      "mixed"   alternate the two per item.
    """
    rng = np.random.default_rng(seed)
    tracks, meta = [], []
    for hidden_gate, goal, item in product(range(2), range(2), range(repeat)):
        switch_frame = int(rng.integers(8, 11))
        switch_ms = switch_frame * FRAME_MS + int(rng.integers(1, FRAME_MS))
        occlude_from = int(rng.integers(4, 7))
        drawn_reveal = int(rng.integers(13, 22))
        reveal = FRAMES if reveal_mode == "never" else drawn_reveal
        assert 2 <= occlude_from < switch_frame < min(reveal, FRAMES)
        if flip_gate_mode == "hidden":
            flip_gate = hidden_gate
        elif flip_gate_mode == "other":
            flip_gate = 1 - hidden_gate
        else:
            flip_gate = hidden_gate if item % 2 == 0 else 1 - hidden_gate
        changed = 3 ^ (1 << flip_gate) if flip else 3
        masks = tuple(3 if frame < occlude_from else changed for frame in range(FRAMES))
        readings = tuple(
            base.visible_reading(world, hidden_gate if occlude_from <= frame < reveal else -1)
            for frame, world in enumerate(masks)
        )
        tracks.append(base.Track(f"{split}-h{hidden_gate}f{flip_gate}-{goal}-{item:03d}",
                                 "hidden_change" if flip else split,
                                 masks, readings, (0,) * FRAMES, goal, switch_ms, 3))
        meta.append({"hidden_gate": hidden_gate, "flip_gate": flip_gate,
                     "occlude_from": occlude_from, "reveal": reveal,
                     "flip": flip, "reveal_mode": reveal_mode,
                     "shortcut_trap": flip and flip_gate != hidden_gate})
    return tracks, meta


def verify_fixtures(tracks, meta):
    base.verify_fixture(tracks)
    for track, info in zip(tracks, meta):
        gate, start, reveal = info["hidden_gate"], info["occlude_from"], info["reveal"]
        flip_gate = info.get("flip_gate", gate)
        changed = 3 ^ (1 << flip_gate) if info["flip"] else 3
        for frame, reading in enumerate(track.readings):
            inside = start <= frame < reveal
            assert (HIDDEN in reading) == inside, (track.key, frame)
            assert track.gate_masks[frame] == (3 if frame < start else changed), (track.key, frame)
            if inside:
                assert reading == base.visible_reading(changed, gate), (track.key, frame)
        assert track.hold_mask == track.gate_masks[0] == 3, track.key
        assert sum(r == (HIDDEN, HIDDEN) for r in track.readings) == 0, track.key
        assert sum(bool(w) for w in track.wheel) == 0, track.key


def collect(tracks, model, rwkv, codec, batch):
    paths = {mode: [] for mode in MODES}
    for block in base.chunks(tracks, batch):
        traces, _ = base.rollout_block(block, model, rwkv, codec)
        for mode in MODES:
            paths[mode].extend(traces[mode])
    return paths


def tick_counts(tracks, traces, meta):
    """Count feasible virtual ticks by outcome for each observation window."""
    buckets = {key: np.zeros(len(CATEGORIES), dtype=np.int64)
               for key in ("before_occlusion", "hidden_window", "after_reveal")}
    for track, trace, info in zip(tracks, traces, meta, strict=True):
        for frame in range(base.WARMUP_FRAMES, FRAMES):
            start = frame * FRAME_MS
            sent, applied = trace["requested"][frame], trace["applied"][frame]
            mask = track.gate_masks[frame]
            if frame < info["occlude_from"]:
                key = "before_occlusion"
            elif frame < info["reveal"]:
                key = "hidden_window"
            else:
                key = "after_reveal"
            for stamp in range(start + base.MOTOR_MS, start + FRAME_MS + 1, base.MOTOR_MS):
                expected = base.grid.route(mask, track.goal(stamp))
                if expected == base.WAIT:
                    continue
                kind = base.result_kind(sent, applied, mask, expected)
                buckets[key][CATEGORIES.index(kind)] += 1
    return {key: value.tolist() for key, value in buckets.items()}


def window_counts(tracks, runs, meta):
    result = {}
    for mode in MODES:
        per_seed = [tick_counts(tracks, run["traces"][mode], meta) for run in runs]
        result[mode] = {key: np.asarray([seed[key] for seed in per_seed]).sum(0).tolist()
                        for key in per_seed[0]}
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, default=base.grid.MODEL_PATH)
    cli.add_argument("--output", type=Path, default=None)
    cli.add_argument("--batch", type=int, default=32)
    cli.add_argument("--epochs", type=int, default=18)
    cli.add_argument("--train-repeat", type=int, default=4)
    cli.add_argument("--validation-repeat", type=int, default=1)
    cli.add_argument("--repeat", type=int, default=96, help="Rollout tracks per gate x goal cell.")
    cli.add_argument("--reveal", choices=("random", "never"), default="random",
                     help="'never' keeps the changed gate hidden for the whole rollout.")
    cli.add_argument("--quick", action="store_true", help="One head seed and a small rollout.")
    args = cli.parse_args()
    if args.output is None:
        suffix = "" if args.reveal == "random" else f"_{args.reveal}hidden"
        args.output = ROOT / f"rwkv_hidden_flip{suffix}_results.json"
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("frozen RWKV-7 requires CUDA with BF16")
    torch.set_num_threads(4)
    started = time.perf_counter()

    # Identical training fixtures and seeds as the main ablation.
    train_tracks = base.make_tracks("train", args.train_repeat, 51421)
    validation_tracks = base.make_tracks("validation", args.validation_repeat, 74391)
    for group in (train_tracks, validation_tracks):
        base.verify_fixture(group)

    repeat = 8 if args.quick else args.repeat
    steady_tracks, steady_meta = build_fixtures("steady", repeat, 45017, flip=False, reveal_mode=args.reveal)
    flip_tracks, flip_meta = build_fixtures("change", repeat, 45017, flip=True, reveal_mode=args.reveal)
    verify_fixtures(steady_tracks, steady_meta)
    verify_fixtures(flip_tracks, flip_meta)

    print(f"tracks: train {len(train_tracks)}, validation {len(validation_tracks)}, "
          f"steady {len(steady_tracks)}, change {len(flip_tracks)}", flush=True)
    rwkv = base.FrozenRWKV(args.model)
    verified = rwkv.verify()
    codec = base.SensorAndGoalCodec(rwkv.engine)
    train = tuple(x.to(rwkv.device) for x in base.training_rows(train_tracks, rwkv, codec, args.batch, 30511))
    validation = tuple(x.to(rwkv.device) for x in base.training_rows(validation_tracks, rwkv, codec, args.batch, 81240))
    fitted = [base.fit_heads(train, validation, rwkv, seed, args.epochs)
              for seed in (base.SEEDS[:1] if args.quick else base.SEEDS)]
    del train, validation
    torch.cuda.empty_cache()

    runs = {"steady": [], "change": []}
    for model, checkpoint in fitted:
        for name, group in (("steady", steady_tracks), ("change", flip_tracks)):
            runs[name].append({"fit": checkpoint, "traces": collect(group, model, rwkv, codec, args.batch)})
            print(f"{name} rollouts done, seed {checkpoint['seed']}", flush=True)

    steady_accuracy, _, _ = base.aggregate(steady_tracks, runs["steady"])
    change_accuracy, _, _ = base.aggregate(flip_tracks, runs["change"])

    windows = {}
    for name, group, meta in (("steady", steady_tracks, steady_meta), ("change", flip_tracks, flip_meta)):
        windows[name] = window_counts(group, runs[name], meta)

    result = {
        "ran_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "rwkv": rwkv.engine.identity,
        "verification": verified,
        "config": {
            "purpose": "Occlusion-window hidden gate change; the retained arm carries a stale belief.",
            "frame_ms": FRAME_MS, "frame_count": FRAMES, "warmup_frames": base.WARMUP_FRAMES,
            "epochs": args.epochs, "head_seeds": [checkpoint["seed"] for _, checkpoint in fitted],
            "training_tracks": len(train_tracks), "validation_tracks": len(validation_tracks),
            "tracks_per_condition": repeat,
            "reveal_mode": args.reveal,
            "steady_control": "Identical fixtures with gate truth pinned open; no hidden change.",
            "change_fixture": "Both gates open before occlusion; the occluded gate closes for good at "
                              "the first occluded frame and never reopens. Readings stay HIDDEN for "
                              + ("the whole rollout." if args.reveal == "never" else "frames up to the reveal."),
            "scoring": "The accuracy tables use rwkv_chain_ablation.evaluate_track. "
                       "window_counts tabulates feasible ticks before, during and after each "
                       "track's occlusion across all seeds, including target propagation.",
            "note": "Both arms share one fitted head set per seed; only the recurrent state is masked.",
        },
        "steady_accuracy": steady_accuracy,
        "change_accuracy": change_accuracy,
        "window_counts": windows,
        "runs": runs,
        "wall_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({"wall_seconds": result["wall_seconds"],
                      "partial_accuracy": {name: result[f"{name}_accuracy"]["partial"] for name in
                                           ("steady", "change")}},
                     indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
