"""Paired closed-loop rollout with frozen RWKV-7 and continuous latent messages."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

# The local RWKV TorchScript kernels don't expose storage for vmap's tensors.
# Disable JIT in this experiment process, before importing PyTorch.
os.environ["PYTORCH_JIT"] = "0"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import grid_experiment as grid
from rwkv_runtime import TorchEngine


FRAME_MS = 50
MOTOR_MS = 10
HORIZON_MS = 400
FRAMES = 27
WARMUP_FRAMES = 3
KINDS = ("clear", "partial", "wheel_noise", "camera_pause")
MODES = ("retained", "reset")
WAIT = grid.WAIT
HIDDEN = 2
IDLE, MOVED, BLOCKED = range(3)
CODE_WIDTH = 12
MODEL_WIDTH = 48
SEEDS = (101, 202, 303)
ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Track:
    key: str
    kind: str
    gate_masks: tuple[int, ...]
    readings: tuple[tuple[int, int], ...]
    wheel: tuple[int, ...]
    goal_before: int
    switch_ms: int
    hold_mask: int

    def revision(self, stamp_ms):
        return int(stamp_ms >= self.switch_ms)

    def goal(self, stamp_ms):
        return self.goal_before ^ self.revision(stamp_ms)


def visible_reading(mask, hidden_gate):
    return tuple(
        HIDDEN if hidden_gate in (gate, 2) else (mask >> gate) & 1
        for gate in (0, 1)
    )


def make_tracks(split, repeat, seed):
    rng = np.random.default_rng(seed)
    tracks = []
    for kind, mask, hidden_gate, goal, item in product(KINDS, range(4), range(2), range(2), range(repeat)):
        switch_frame = int(rng.integers(8, 11))
        switch_ms = switch_frame * FRAME_MS + int(rng.integers(1, FRAME_MS))
        occlude_from = int(rng.integers(4, 7))
        # Separate clocks prevent a sensor interruption from announcing a target switch.
        reveal = int(rng.integers(13, 22))
        pause_start = int(rng.integers(6, 12))
        noise_start = int(rng.integers(6, 12))
        masks = (int(rng.integers(0, 4)), int(rng.integers(0, 4))) + (mask,) * 21
        masks += (int(rng.integers(0, 4)),) * (FRAMES - len(masks))
        readings, wheel = [], []
        for frame, world in enumerate(masks):
            missing = hidden_gate if kind != "clear" and occlude_from <= frame < reveal else -1
            if kind == "camera_pause" and pause_start <= frame < pause_start + 4:
                missing = 2
            readings.append(visible_reading(world, missing))
            wheel.append(int(rng.integers(1, 7))
                         if kind == "wheel_noise" and noise_start <= frame < noise_start + 6 else 0)
        tracks.append(Track(f"{split}-{kind}-{mask}{hidden_gate}{goal}-{item:02d}", kind, masks,
                            tuple(readings), tuple(wheel), goal, switch_ms, mask))
    return tracks


def robot_step(command, available):
    """Return the physically applied direction and the newest motor feedback."""
    if command == WAIT:
        return WAIT, IDLE
    if available & (1 << command):
        return command, MOVED
    return WAIT, BLOCKED


def verify_fixture(tracks):
    for track in tracks:
        assert track.readings[2] == visible_reading(track.hold_mask, -1)
        assert track.revision(0) == 0 and track.revision(track.switch_ms) == 1
        assert sum(bool(x) for x in track.wheel) == (6 if track.kind == "wheel_noise" else 0)
        assert sum(r == (HIDDEN, HIDDEN) for r in track.readings) == (4 if track.kind == "camera_pause" else 0)
        for mask, reading in zip(track.gate_masks, track.readings):
            for gate, signal in enumerate(reading):
                if signal == HIDDEN:
                    alternative = (-1 if HIDDEN not in reading else
                                   2 if reading == (HIDDEN, HIDDEN) else gate)
                    assert visible_reading(mask ^ (1 << gate), alternative) == reading
                else:
                    assert signal == (mask >> gate) & 1


class SensorAndGoalCodec:
    """Fixed dense codebook and linear adapter into the pretrained RWKV input space."""

    def __init__(self, engine):
        names = {
            "left": (" closed", " open", " hidden"),
            "right": (" blocked", " accessible", " unseen"),
            "wheel": (" wheel", " spin", " motor", " road", " axle", " dust", " speed"),
            "feedback": (" idle", " moving", " stuck"),
            "goal": (" left", " right"),
        }
        gain = {"left": 1.0, "right": 1.0, "wheel": 0.47, "feedback": 0.24, "goal": 0.32}
        weight = engine.model.z["emb.weight"]
        generator = torch.Generator().manual_seed(8142)
        self.codes, self.adapter = {}, {}
        for lane, labels in names.items():
            q, _ = torch.linalg.qr(torch.randn(CODE_WIDTH, len(labels), generator=generator))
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

    def sensor(self, readings, wheel):
        return torch.stack((self.codes["left"][readings[:, 0]], self.codes["right"][readings[:, 1]],
                            self.codes["wheel"][wheel]), dim=1)

    def embed(self, percept, feedback, target):
        entries = (*percept.unbind(1), feedback, target)
        merged = sum(vector @ self.adapter[name] for name, vector in zip(self.adapter, entries))
        denom = merged.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
        return (merged * (self.native_scale / denom)).to(self.dtype)


class FrozenRWKV:
    def __init__(self, model_path):
        os.environ["RWKV_DE_VERSION"] = "0"
        os.environ["RWKV_JIT_ON"] = "0"
        self.engine = TorchEngine(model_path)
        self.model = self.engine.model
        self.vector_forward = torch.vmap(self.model.forward_one_alt, in_dims=(0, 0))
        self.layers = (1, 7, 15, self.model.args.n_layer - 1)
        self.width = self.model.args.n_embd * 2 * len(self.layers)
        self.device = self.model.z["emb.weight"].device

    def zeros(self, batch):
        return [x.unsqueeze(0).expand((batch, *x.shape)).contiguous()
                for x in self.model.generate_zero_state()]

    def features(self, state):
        pooled = []
        for layer in self.layers:
            matrix = state[layer * 3 + 1]
            pooled.extend((matrix.mean(-1).flatten(1), matrix.mean(-2).flatten(1)))
        return torch.cat(pooled, dim=1)

    def forward(self, input_vectors, state):
        _, updated = self.vector_forward(input_vectors, state)
        return self.features(updated), updated

    @torch.inference_mode()
    def verify(self):
        token_ids = [self.engine.pipeline.encode(s)[0] for s in (" open", " closed", " hidden")]
        native_state = self.model.generate_zero_state()
        vector_state = self.model.generate_zero_state()
        for token in token_ids:
            expected, native_state = self.model.forward([token], native_state)
            vector = self.model.z["emb.weight"][token]
            output, vector_state = self.model.forward_one_alt(vector, vector_state)
            assert torch.equal(expected, output)
            assert all(torch.equal(a, b) for a, b in zip(native_state, vector_state))
        embeddings = self.model.z["emb.weight"][token_ids]
        batched, _ = self.forward(embeddings, self.zeros(len(token_ids)))
        rows = []
        for embedding in embeddings:
            _, updated = self.model.forward_one_alt(embedding, self.model.generate_zero_state())
            rows.append(self.features([x[None] for x in updated]))
        single = torch.cat(rows)
        min_similarity = float(F.cosine_similarity(batched, single).min())
        max_error = float((batched - single).abs().max())
        assert min_similarity > 0.999, (min_similarity, max_error)
        return {"native_three_steps_bitwise_equal": True, "batch_vs_single_pool_min_cosine": min_similarity,
                "batch_vs_single_pool_max_abs_error": max_error}


class ControlHeads(nn.Module):
    """Middle-layer condition output, shared action head, and local reference decoder."""

    def __init__(self, rwkv_width):
        super().__init__()
        self.state_projection = nn.Sequential(nn.Linear(rwkv_width, 64), nn.LayerNorm(64), nn.GELU())
        self.condition_head = nn.Linear(64 + CODE_WIDTH, MODEL_WIDTH)
        self.sense_input = nn.Linear(CODE_WIDTH, MODEL_WIDTH)
        self.feedback_input = nn.Linear(CODE_WIDTH, MODEL_WIDTH)
        self.positions = nn.Parameter(torch.randn(6, MODEL_WIDTH) * 0.03)
        self.action_query = nn.Parameter(torch.randn(1, MODEL_WIDTH) * 0.03)
        self.transformer = nn.TransformerEncoderLayer(
            MODEL_WIDTH, 4, dim_feedforward=96, activation="gelu", dropout=0, batch_first=True, norm_first=True
        )
        self.action_head = nn.Sequential(nn.LayerNorm(MODEL_WIDTH), nn.Linear(MODEL_WIDTH, 8), nn.Tanh())
        self.motor_decoder = nn.Linear(8, 3)
        self.register_buffer("state_mean", torch.zeros(rwkv_width))
        self.register_buffer("state_scale", torch.ones(rwkv_width))

    def condition(self, state_features, held_goal):
        norm = ((state_features - self.state_mean) / self.state_scale).clamp(-8, 8)
        return self.condition_head(torch.cat((self.state_projection(norm), held_goal), dim=1))

    def perceive_and_act(self, sensor, newest_feedback, active_condition):
        query = self.action_query.expand(len(sensor), 1, -1)
        slots = torch.cat((self.sense_input(sensor), self.feedback_input(newest_feedback)[:, None],
                           active_condition[:, None], query), dim=1)
        actions = self.action_head(self.transformer(slots + self.positions)[:, -1])
        # Use a fixed calibrated perception branch so no changing encoder invalidates frozen-state training data.
        return sensor, actions


@dataclass
class SensorBatch:
    readings: torch.Tensor
    wheel: torch.Tensor
    goal: torch.Tensor
    mask: np.ndarray

    @classmethod
    def build(cls, tracks, device):
        lens = torch.arange(FRAMES, device=device) * FRAME_MS
        switches = torch.tensor([t.switch_ms for t in tracks], device=device)
        initial = torch.tensor([t.goal_before for t in tracks], device=device)
        return cls(torch.tensor([t.readings for t in tracks], device=device).transpose(0, 1),
                   torch.tensor([t.wheel for t in tracks], device=device).T,
                   initial[None, :] ^ (lens[:, None] >= switches), 
                   np.asarray([t.gate_masks for t in tracks]).T)


def choose_for_training(track, frame, rng):
    mode = int(rng.integers(0, 4))
    goal = track.goal(max(0, (frame - 1) * FRAME_MS))
    world = track.gate_masks[frame]
    sensed = sum((reading == 1) << gate for gate, reading in enumerate(track.readings[frame]))
    if mode == 0:
        return rng.integers(0, 3)
    if mode == 1:
        return grid.route(sensed, goal)
    return grid.route(world, goal)


def masked_state(previous, zero, batch):
    return [torch.cat((old[:batch], blank[batch:]), dim=0) for old, blank in zip(previous, zero)]


def chunks(tracks, batch):
    for start in range(0, len(tracks), batch):
        yield tracks[start:start + batch]


@torch.no_grad()
def training_rows(tracks, rwkv, codec, batch, seed):
    rng = np.random.default_rng(seed)
    gathered = [[] for _ in range(6)]
    both = list(chunks(tracks, batch))
    for block_index, block in enumerate(both, 1):
        n = len(block)
        stream = SensorBatch.build(block, rwkv.device)
        demo = np.asarray([[choose_for_training(case, i, rng) for case in block] for i in range(FRAMES)])
        zero = rwkv.zeros(2 * n)
        state = zero
        last = torch.zeros((2 * n, rwkv.width), device=rwkv.device)
        feedback_ids = torch.zeros(n, device=rwkv.device, dtype=torch.long)
        for frame in range(FRAMES):
            percept = codec.sensor(stream.readings[frame], stream.wheel[frame])
            goal = codec.codes["goal"][stream.goal[frame]]
            feedback = codec.codes["feedback"][feedback_ids]
            if frame >= WARMUP_FRAMES:
                previous = stream.goal[frame - 1]
                previous_goal = codec.codes["goal"][previous]
                true_world = stream.mask[frame].tolist()
                label = torch.tensor([grid.route(m, p) for m, p in zip(true_world, previous.tolist())],
                                     device=rwkv.device)
                mask = torch.tensor(true_world, device=rwkv.device)
                values = (last, previous_goal.repeat(2, 1), percept.repeat(2, 1, 1),
                          feedback.repeat(2, 1), label.repeat(2), mask.repeat(2))
                for column, values_at_frame in zip(gathered, values):
                    column.append(values_at_frame.cpu())
            if frame + 1 < FRAMES:
                vector = codec.embed(percept, feedback, goal).repeat(2, 1)
                last, state = rwkv.forward(vector, masked_state(state, zero, n))
            ids = [robot_step(int(a), int(m))[1] for a, m in zip(demo[frame], stream.mask[frame])]
            feedback_ids = torch.tensor(ids, device=rwkv.device)
        print(f"Frozen RWKV feature rollouts {block_index}/{len(both)} ({n} paired training tracks)", flush=True)
    result = tuple(torch.cat(column) for column in gathered)
    assert torch.isfinite(result[0]).all()
    return result


def fit_heads(train, valid, rwkv, seed, epochs):
    torch.manual_seed(seed)
    model = ControlHeads(rwkv.width).to(rwkv.device)
    with torch.no_grad():
        model.state_mean.copy_(train[0].mean(0))
        model.state_scale.copy_(train[0].std(0, unbiased=False).clamp_min(1e-5))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
    shuffled = torch.Generator().manual_seed(seed)
    best = None
    for epoch in range(epochs):
        model.train()
        for ids in torch.randperm(len(train[0]), generator=shuffled).split(192):
            state, goal, percept, body, labels, availability = (column[ids].to(rwkv.device) for column in train)
            _, reference = model.perceive_and_act(percept, body, model.condition(state, goal))
            logits = model.motor_decoder(reference)
            bad = (availability[:, None] & torch.tensor([1, 2], device=rwkv.device)[None]) == 0
            # Make attempting a closed route cost slightly more than a feasible alternate or a wait.
            invalid_mass = (logits.softmax(1)[:, :2] * bad).sum(1).mean()
            loss = F.cross_entropy(logits, labels) + 0.15 * invalid_mass
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        correct, validation_loss = 0, 0.0
        with torch.no_grad():
            for ids in torch.arange(len(valid[0])).split(384):
                state, goal, percept, body, labels, _ = (column[ids].to(rwkv.device) for column in valid)
                _, reference = model.perceive_and_act(percept, body, model.condition(state, goal))
                logits = model.motor_decoder(reference)
                correct += int((logits.argmax(1) == labels).sum())
                validation_loss += float(F.cross_entropy(logits, labels, reduction="sum"))
        rank = correct, -validation_loss
        if best is None or rank > best[0]:
            best = (rank, epoch + 1, {key: value.detach().cpu().clone() for key, value in model.state_dict().items()})
    model.load_state_dict(best[2])
    print(f"Seed {seed}: epoch {best[1]}, held-out imitation accuracy {best[0][0]}/{len(valid[0])}", flush=True)
    return model, {"seed": seed, "epoch": best[1], "correct": best[0][0], "total": len(valid[0]),
                   "trainable_parameters": sum(p.numel() for p in model.parameters())}

@torch.inference_mode()
def rollout_block(tracks, model, rwkv, codec, modes=MODES, profile=False):
    n = len(tracks)
    readings = SensorBatch.build(tracks * len(modes), rwkv.device)
    batch = n * len(modes)
    zero = rwkv.zeros(batch)
    state = zero
    condition = torch.zeros((batch, MODEL_WIDTH), device=rwkv.device)
    feedback_ids = torch.zeros(batch, device=rwkv.device, dtype=torch.long)
    switch_times = torch.tensor([t.switch_ms for t in tracks] * len(modes), device=rwkv.device)
    revisions = torch.zeros(batch, device=rwkv.device, dtype=torch.long)
    condition_versions = torch.full_like(revisions, -1)
    held_goal = codec.codes["goal"][readings.goal[0]]
    next_goal = codec.codes["goal"][1 - readings.goal[0]]
    commands, actuals, feedback, versions, times = [], [], [], [], []
    for frame in range(FRAMES):
        if profile:
            torch.cuda.synchronize()
            start = time.perf_counter()
        sensor = codec.sensor(readings.readings[frame], readings.wheel[frame])
        body = codec.codes["feedback"][feedback_ids]
        perceived, reference = model.perceive_and_act(sensor, body, condition)
        command = model.motor_decoder(reference).argmax(1)
        if frame == 0:
            command.fill_(WAIT)
        changed = (revisions == 0) & (switch_times <= frame * FRAME_MS)
        held_goal = torch.where(changed[:, None], next_goal, held_goal)
        revisions = revisions + changed.to(revisions.dtype)
        if modes == MODES:
            previous = masked_state(state, zero, n)
        else:
            previous = state if modes == ("retained",) else zero
        hidden, state = rwkv.forward(codec.embed(perceived, body, held_goal), previous)
        condition = model.condition(hidden, held_goal)
        intent, applied_versions = torch.stack((command, condition_versions)).tolist()
        condition_versions = revisions
        plant = [robot_step(a, int(mask)) for a, mask in zip(intent, readings.mask[frame])]
        applied, feedback_on_motor = zip(*plant)
        feedback_ids = torch.tensor(feedback_on_motor, device=rwkv.device)
        if profile:
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
        commands.append(intent)
        actuals.append(applied)
        feedback.append(feedback_on_motor)
        versions.append(applied_versions)
    primary = np.asarray(commands).T.tolist()
    actual = np.asarray(actuals).T.tolist()
    receipts = np.asarray(feedback).T.tolist()
    revision_receipts = np.asarray(versions).T.tolist()
    trajectories = {}
    for offset, mode in enumerate(modes):
        trajectories[mode] = [dict(track=track.key, requested=primary[offset * n + i],
                                   applied=actual[offset * n + i], feedback=receipts[offset * n + i],
                                   reference_revision=revision_receipts[offset * n + i])
                              for i, track in enumerate(tracks)]
    return trajectories, times


def result_kind(requested, applied, mask, expected):
    if requested != WAIT and not mask & (1 << requested):
        return "invalid_attempt"
    if applied == expected:
        return "correct"
    if applied == WAIT:
        return "unnecessary_wait"
    return "feasible_alternate"


def evaluate_track(track, trace):
    stats = {name: [0, 0, 0, 0] for name in
             ("visible", "partial", "partial_including_switch", "hidden_preferred",
              "wheel_noise_partial", "camera_pause")}
    switching_frame = track.switch_ms // FRAME_MS
    hidden_when_published = track.readings[switching_frame].count(HIDDEN)
    eligible = track.hold_mask == 3 and all(
        track.gate_masks[i] == 3
        for i in range(switching_frame, math.ceil((track.switch_ms + HORIZON_MS) / FRAME_MS))
    )
    first_adoption = math.ceil(track.switch_ms / FRAME_MS) * FRAME_MS
    first_reference = first_adoption + FRAME_MS
    first_motor = first_reference + MOTOR_MS
    observed_latency, first_matching_latency = None, None
    already_matching = False
    for frame in range(WARMUP_FRAMES, FRAMES):
        t0 = frame * FRAME_MS
        mask = track.gate_masks[frame]
        occlusion = track.readings[frame].count(HIDDEN)
        consumed_revision = trace["reference_revision"][frame]
        assert consumed_revision == track.revision(t0 - FRAME_MS)
        sent, applied = trace["requested"][frame], trace["applied"][frame]
        assert robot_step(sent, mask) == (applied, trace["feedback"][frame])
        for stamp in range(t0 + MOTOR_MS, t0 + FRAME_MS + 1, MOTOR_MS):
            live_goal = track.goal(stamp)
            expected = grid.route(mask, live_goal)
            kind = result_kind(sent, applied, mask, expected)
            latest_version = consumed_revision == track.revision(stamp)
            if eligible and stamp < track.switch_ms:
                already_matching = applied == 1 - track.goal_before
            if eligible and track.switch_ms <= stamp <= track.switch_ms + HORIZON_MS and kind == "correct":
                if first_matching_latency is None:
                    first_matching_latency = stamp - track.switch_ms
                if observed_latency is None and consumed_revision == 1:
                    observed_latency = stamp - track.switch_ms
            if expected == WAIT:
                continue
            number = ("correct", "unnecessary_wait", "feasible_alternate", "invalid_attempt").index(kind)
            if occlusion == 1:
                stats["partial_including_switch"][number] += 1
            if latest_version:
                bucket = ("visible", "partial", "camera_pause")[occlusion]
                stats[bucket][number] += 1
                if occlusion == 1 and track.readings[frame][live_goal] == HIDDEN:
                    stats["hidden_preferred"][number] += 1
                if occlusion == 1 and track.wheel[frame] > 0:
                    stats["wheel_noise_partial"][number] += 1
    if observed_latency is not None:
        assert first_motor <= track.switch_ms + observed_latency
    switch = None
    if eligible:
        switch = {"track": track.key, "kind": track.kind, "camera_at_switch": hidden_when_published,
                  "new_goal_hidden": track.readings[switching_frame][track.goal(track.switch_ms)] == HIDDEN,
                  "goal_published_ms": track.switch_ms, "rwkv_adopted_ms": first_adoption,
                  "rwkv_condition_published_ms": first_reference,
                  "transformer_condition_read_ms": first_reference,
                  "first_new_reference_published_ms": first_reference + 1,
                  "first_eligible_motor_tick_ms": first_motor,
                  "first_correct_motor_tick_ms": None if observed_latency is None else track.switch_ms + observed_latency,
                  "delay_ms": observed_latency, "first_matching_delay_ms": first_matching_latency,
                  "already_moving_in_new_direction_at_switch": already_matching}
    return stats, switch


def empirical_quantile(values, q):
    values = sorted(values)
    return values[max(0, math.ceil(len(values) * q) - 1)] if values else None


def latency_summary(rows, key="delay_ms"):
    if not rows:
        return {}
    observed = sorted(row[key] for row in rows if row[key] is not None)

    def by_total(q):
        rank = math.ceil(q * len(rows)) - 1
        return observed[rank] if rank < len(observed) else None

    return {"events": len(rows), "responded": len(observed), "censored": len(rows) - len(observed),
            "median_ms_with_censoring": by_total(0.5), "p90_ms_with_censoring": by_total(0.9),
            "up_to_150ms": sum(t <= 150 for t in observed), "up_to_250ms": sum(t <= 250 for t in observed),
            "restricted_mean_ms": float(np.mean([*observed, *([HORIZON_MS] * (len(rows) - len(observed)))])),
            "new_version_earliest_possible_median_ms": empirical_quantile(
                [r["first_eligible_motor_tick_ms"] - r["goal_published_ms"] for r in rows], 0.5),
            "already_moving_in_new_direction": sum(r["already_moving_in_new_direction_at_switch"] for r in rows)}


def timing_subset(row, selection):
    if selection == "all":
        return True
    if selection == "while_occluded":
        return row["camera_at_switch"] > 0
    if selection == "partly_occluded":
        return row["camera_at_switch"] == 1
    if selection == "camera_pause":
        return row["camera_at_switch"] == 2
    if selection == "new_goal_hidden":
        return row["new_goal_hidden"]
    return row["camera_at_switch"] == 0


def compare_delays(retained, reset, key="delay_ms"):
    assert [x["track"] for x in retained] == [x["track"] for x in reset]
    pairs = [(a[key], b[key]) for a, b in zip(retained, reset)]
    complete = [b - a for a, b in pairs if a is not None and b is not None]
    clipped = [(HORIZON_MS if a is None else a, HORIZON_MS if b is None else b) for a, b in pairs]
    delta = [b - a for a, b in clipped]
    n_faster = sum(a is not None and (b is None or a < b) for a, b in pairs)
    n_slower = sum(b is not None and (a is None or b < a) for a, b in pairs)
    return {"paired": len(pairs), "both_responded": len(complete),
            "both_responded_median_reset_minus_retained_ms": float(np.median(complete)) if complete else None,
            "within_window_retained_faster": n_faster,
            "within_window_reset_faster": n_slower,
            "within_window_tied_or_both_censored": len(pairs) - n_faster - n_slower,
            "restricted_mean_reset_minus_retained_ms": float(np.mean(delta)) if delta else None}


def aggregate(tracks, runs):
    stats_by_mode = {m: [] for m in MODES}
    switches_by_mode = {m: [] for m in MODES}
    for run in runs:
        for mode in MODES:
            paired = [evaluate_track(case, trace) for case, trace in zip(tracks, run["traces"][mode])]
            stats_by_mode[mode].append([s for s, _ in paired])
            switches_by_mode[mode].extend([s for _, s in paired if s is not None])
    categories = list(stats_by_mode["retained"][0][0])
    accuracy = {}
    bootstrap = np.random.default_rng(911445).integers(0, len(tracks), (1500, len(tracks)))
    for scope in categories:
        tables = {}
        paired_case = {}
        for mode in MODES:
            values = np.asarray([[episode[scope] for episode in seed] for seed in stats_by_mode[mode]])
            paired_case[mode] = values.sum(axis=0)
            correct, wait, alternate, invalid = map(int, values.sum(axis=(0, 1)))
            total = correct + wait + alternate + invalid
            tables[mode] = {"correct": correct, "total": total, "unnecessary_wait": wait,
                            "feasible_alternate": alternate, "invalid_attempt": invalid,
                            "accuracy": correct / total if total else None,
                            "accuracy_by_seed": (values[:, :, 0].sum(1) / values.sum(axis=(1, 2))).tolist()
                            if total else []}
        r = paired_case["retained"]
        z = paired_case["reset"]
        assert np.array_equal(r.sum(1), z.sum(1))
        samples_n = r.sum(1)[bootstrap].sum(1)
        valid = samples_n > 0
        samples_delta = (r[:, 0] - z[:, 0])[bootstrap].sum(1)[valid] / samples_n[valid]
        if len(samples_delta):
            tables["paired_gain_pp"] = 100 * (tables["retained"]["accuracy"] - tables["reset"]["accuracy"])
            tables["track_bootstrap_95_pct_pp"] = (100 * np.quantile(samples_delta, [0.025, 0.975])).tolist()
        accuracy[scope] = tables
    timings = {}
    for selection in ("all", "visible", "while_occluded", "partly_occluded", "new_goal_hidden", "camera_pause"):
        grouped = {mode: [r for r in switches_by_mode[mode] if timing_subset(r, selection)] for mode in MODES}
        timings[selection] = {mode: latency_summary(grouped[mode]) for mode in MODES}
        timings[selection]["paired"] = compare_delays(grouped["retained"], grouped["reset"])
        timings[selection]["matching_regardless_of_reference_revision"] = {
            mode: latency_summary(grouped[mode], "first_matching_delay_ms") for mode in MODES}
        timings[selection]["matching_regardless_of_reference_revision"]["paired"] = compare_delays(
            grouped["retained"], grouped["reset"], "first_matching_delay_ms")
    return accuracy, timings, switches_by_mode


def clock_profile(model, rwkv, codec, tracks):
    measurements = {mode: [] for mode in MODES}
    for i, track in enumerate(tracks):
        order = MODES if i % 2 == 0 else MODES[::-1]
        for mode in order:
            _, times = rollout_block([track], model, rwkv, codec, (mode,), profile=True)
            measurements[mode].extend(times[WARMUP_FRAMES:])
    return {m: {"steps": len(t), "p50_wall_ms": float(np.median(t)),
                "p95_wall_ms": float(np.quantile(t, 0.95)), "over_50_ms": sum(x > FRAME_MS for x in t)}
            for m, t in measurements.items()}


def save_results(destination, result):
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with NamedTemporaryFile("w", dir=destination.parent, suffix=".tmp", encoding="utf-8", delete=False) as out:
            pending = Path(out.name)
            json.dump(result, out, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            out.write("\n")
        pending.replace(destination)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, default=grid.MODEL_PATH)
    cli.add_argument("--output", type=Path, default=ROOT / "rwkv_chain_ablation_results.json")
    cli.add_argument("--batch", type=int, default=32)
    cli.add_argument("--epochs", type=int, default=18)
    cli.add_argument("--train-repeat", type=int, default=4)
    cli.add_argument("--validation-repeat", type=int, default=1)
    cli.add_argument("--test-repeat", type=int, default=6)
    cli.add_argument("--quick", action="store_true", help="Use training/validation only for a short smoke run.")
    args = cli.parse_args()
    if min(args.batch, args.epochs, args.train_repeat, args.validation_repeat, args.test_repeat) < 1:
        cli.error("positive batch, epochs and repeat counts are required")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("RWKV-7 measured configuration requires CUDA with BF16")
    torch.set_num_threads(4)
    started = time.perf_counter()
    groups = [make_tracks("train", args.train_repeat, 51421),
              make_tracks("validation", args.validation_repeat, 74391)]
    evaluation = (groups[1] if args.quick else make_tracks("test", args.test_repeat, 98173))
    for group in [*groups, evaluation]:
        verify_fixture(group)
    print(f"Tracks: training {len(groups[0])}, validation {len(groups[1])}, rollout {len(evaluation)}", flush=True)
    rwkv = FrozenRWKV(args.model)
    verified = rwkv.verify()
    codec = SensorAndGoalCodec(rwkv.engine)
    train = training_rows(groups[0], rwkv, codec, args.batch, 30511)
    validation = training_rows(groups[1], rwkv, codec, args.batch, 81240)
    train = tuple(x.to(rwkv.device) for x in train)
    validation = tuple(x.to(rwkv.device) for x in validation)
    fitted = [fit_heads(train, validation, rwkv, seed, args.epochs) for seed in (SEEDS[:1] if args.quick else SEEDS)]
    del train, validation
    torch.cuda.empty_cache()
    runs = []
    for model, checkpoint in fitted:
        paths = {mode: [] for mode in MODES}
        for block in chunks(evaluation, args.batch):
            traces, _ = rollout_block(block, model, rwkv, codec)
            for mode in MODES:
                paths[mode].extend(traces[mode])
        runs.append({"fit": checkpoint, "traces": paths})
        print(f"Completed real closed-loop rollouts for both modes, seed {checkpoint['seed']}", flush=True)
    accuracy, latencies, switch_rows = aggregate(evaluation, runs)
    wall = {} if args.quick else clock_profile(fitted[0][0], rwkv, codec, (evaluation[0], evaluation[-1]))
    config = {
        "frame_ms": FRAME_MS, "local_motor_ms": MOTOR_MS, "switch_window_ms": HORIZON_MS,
        "frame_count": FRAMES, "warmup_frames": WARMUP_FRAMES,
        "training_tracks": len(groups[0]), "validation_tracks": len(groups[1]), "rollout_tracks": len(evaluation),
        "rollout_is_heldout": not args.quick, "epochs": args.epochs, "head_seeds": [x["fit"]["seed"] for x in runs],
        "geometry": "Synthetic repeated decisions at a two-gate junction; exogenous gate states and visibility.",
        "control": "Scripted DMST-like publisher sends just current target embedding to the RWKV layer. It holds "
                   "the most recent target in both modes. Frozen RWKV consumes current sensor/feedback/goal "
                   "vectors. Its condition is read by the action Transformer on the next virtual frame. "
                   "The local decoder turns its 8D reference into one of two directions or wait. "
                   "Environment applies the command and feeds back idle/moved/blocked.",
        "training": "Each seed fits one shared set of heads from equal numbers of retained and reset trajectories. "
                    "Training feedback is from a mix of replay policies. Closed-loop test feeds back own actions.",
        "visibility": "A hidden gate emits a single mask code, a paused camera masks both gates. "
                      "Six extra wheel readings do not change gates. Hidden gates are stable across the "
                      "scored occlusion. Only the simulated plant and independent scorer see full gate truth.",
        "time": "Virtual two-clock schedule, not a real-time simulation. At time t sample camera, read last condition "
                "and latch upper target at the middle layer. Reference for this frame is published at t+1, a new "
                "RWKV condition at t+50. Local ticks execute at t+10 through t+50. Physical and protocol delays "
                "are not modeled; batch-one wall compute is measured separately.",
        "switch": "Primary endpoint is first correct applied action carrying new goal revision within 400 ms. "
                  "Also measures first matching motor tick regardless of reference revision. Both gates are "
                  "open throughout the window; wheel and camera interruption clocks are chosen separately.",
        "accuracy": "Primary partial occlusion counts steady-version local ticks with exactly one gate hidden "
                    "and at least one open route. Paused camera (both hidden) is separate. "
                    "Intervals for paired accuracy differences resample tracks, keeping ticks/seeds grouped.",
    }
    result = {"ran_at_utc": datetime.now(timezone.utc).isoformat(), "device": torch.cuda.get_device_name(0),
              "torch": torch.__version__, "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
              "rwkv": rwkv.engine.identity, "verification": verified, "config": config, "accuracy": accuracy,
              "switch_latency": latencies, "batch_one_wall_compute": wall,
              "switch_events": switch_rows, "scenarios": [asdict(t) for t in evaluation], "runs": runs,
              "wall_seconds": time.perf_counter() - started}
    save_results(args.output, result)
    print(json.dumps({k: result[k] for k in ("wall_seconds", "accuracy", "switch_latency", "batch_one_wall_compute")},
                     indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()


