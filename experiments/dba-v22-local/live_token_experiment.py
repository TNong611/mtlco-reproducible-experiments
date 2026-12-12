"""Train a tiny decoder that keeps history while live P/S slots are refreshed."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F


BOS, QUERY, PREFER_A, PREFER_B, GO_A, GO_B, WAIT = range(7)
FIRST_JOB = 7
JOB_COUNT = 8
VOCAB_SIZE = FIRST_JOB + JOB_COUNT
PROMPT_LENGTH = 3
ROUTE_STEPS = 4
PREDICTIONS = ROUTE_STEPS + 2  # confirm the goal, then recall the first route
SLOT_COUNT = 4  # two perception slots, then two current-state slots
WIDTH, HEADS, LAYERS = 32, 4, 2
SEEDS = (101, 202, 303)
ATOL = 1e-4
ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Episode:
    job: int
    preference: int
    sequence: tuple[tuple[int, int], ...]
    alternate_start: bool = field(default=False, compare=False)

    def prompt(self):
        return BOS, FIRST_JOB + self.job, PREFER_A + self.preference

    def expected(self):
        actions = [route(p & s, self.preference) for p, s in self.sequence[:ROUTE_STEPS]]
        if self.alternate_start:
            assert self.sequence[0][0] & self.sequence[0][1] == 3
            actions[0] = GO_A + 1 - self.preference
        return (*actions, FIRST_JOB + self.job, actions[0])


def route(available, preference):
    if available & (1 << preference):
        return GO_A + preference
    if available:
        return GO_A + 1 - preference
    return WAIT


def slots(perception, state):
    return perception & 1, perception >> 1, state & 1, state >> 1


def controlled_cases():
    episodes = []
    for job in range(JOB_COUNT):
        for preference in range(2):
            preferred, alternate = 1 << preference, 1 << (1 - preference)
            episodes.extend((
                Episode(job, preference, ((3, 3), (alternate, 3), (alternate, preferred), (3, preferred), (0, 0), (0, 0))),
                Episode(job, preference, ((3, 3), (3, alternate), (preferred, alternate), (preferred, 3), (0, 0), (0, 0))),
            ))
    return episodes


def random_cases(size, seed, used):
    rng = random.Random(seed)
    episodes = []
    while len(episodes) < size:
        job, preference = rng.randrange(JOB_COUNT), rng.randrange(2)
        versions = tuple((rng.randrange(4), rng.randrange(4)) for _ in range(PREDICTIONS))
        # A minority of traces take the alternate first route when both are legal.
        alternate_start = versions[0] == (3, 3) and rng.random() < 0.25
        episode = Episode(job, preference, versions, alternate_start)
        if episode not in used:
            episodes.append(episode)
            used.add(episode)
    return episodes


def encode_training_rows(episodes, device):
    tokens, versions, targets = [], [], []
    for episode in episodes:
        token_row = list(episode.prompt())
        live_row = [slots(*episode.sequence[0])] * PROMPT_LENGTH
        expected = episode.expected()
        for snap, target in zip(episode.sequence, expected):
            token_row.extend((QUERY, target))
            live_row.extend((slots(*snap), slots(*snap)))
        tokens.append(token_row)
        versions.append(live_row)
        targets.append(expected)
    return tuple(torch.tensor(rows, dtype=torch.long, device=device) for rows in (tokens, versions, targets))


class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.normal = nn.LayerNorm(WIDTH)
        self.query = nn.Linear(WIDTH, WIDTH)
        self.key_value = nn.Linear(WIDTH, 2 * WIDTH)
        self.projection = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(), nn.Linear(2 * WIDTH, WIDTH))
        self.head_size = WIDTH // HEADS
        self.scale = self.head_size ** -0.5

    def to_heads(self, tensor):
        return tensor.unflatten(-1, (HEADS, self.head_size)).transpose(1, 2)

    def finish(self, raw, message):
        vectors = message.transpose(1, 2).flatten(-2)
        hidden = raw + self.projection(vectors)
        return hidden + self.ff(hidden)

    def dense(self, hidden, live, visible):
        normalized = self.normal(hidden)
        query = self.to_heads(self.query(normalized))
        text_k, text_v = (self.to_heads(v) for v in self.key_value(normalized).chunk(2, dim=-1))
        live_k, live_v = (v.unflatten(-1, (HEADS, self.head_size)).permute(0, 3, 1, 2, 4)
                          for v in self.key_value(self.normal(live)).chunk(2, dim=-1))
        text_scores = (query @ text_k.transpose(-1, -2)).masked_fill(~visible, -torch.inf)
        live_scores = (query.unsqueeze(-2) * live_k).sum(-1)
        weights = (torch.cat((text_scores, live_scores), dim=-1) * self.scale).softmax(-1)
        text_weights, live_weights = weights.split((hidden.shape[1], SLOT_COUNT), dim=-1)
        message = text_weights @ text_v + (live_weights.unsqueeze(-1) * live_v).sum(-2)
        return self.finish(hidden, message)

    def incremental(self, hidden, live, history):
        normalized = self.normal(hidden)
        query = self.to_heads(self.query(normalized))
        text_k, text_v = (self.to_heads(v) for v in self.key_value(normalized).chunk(2, dim=-1))
        if history is not None:
            text_k = torch.cat((history[0], text_k), dim=-2)
            text_v = torch.cat((history[1], text_v), dim=-2)
        live_k, live_v = (self.to_heads(v) for v in self.key_value(self.normal(live)).chunk(2, dim=-1))
        key = torch.cat((text_k, live_k), dim=-2)
        value = torch.cat((text_v, live_v), dim=-2)
        weights = ((query @ key.transpose(-2, -1)) * self.scale).softmax(-1)
        return self.finish(hidden, weights @ value), (text_k, text_v)


class LiveDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(VOCAB_SIZE, WIDTH)
        self.positions = nn.Embedding(PROMPT_LENGTH + PREDICTIONS, WIDTH)
        self.values = nn.Embedding(2, WIDTH)
        self.slot_identity = nn.Parameter(torch.randn(SLOT_COUNT, WIDTH) * 0.1)
        self.layers = nn.ModuleList(DecoderLayer() for _ in range(LAYERS))
        self.logits = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, VOCAB_SIZE))

    def dense(self, tokens, live_ids, positions, visible):
        hidden = self.tokens(tokens) + self.positions(positions)
        live = self.values(live_ids) + self.slot_identity
        for layer in self.layers:
            hidden = layer.dense(hidden, live, visible)
        return self.logits(hidden)

    def incremental(self, token, position, live_ids, cache, after_first_layer=None):
        hidden = self.tokens(token).unsqueeze(1) + self.positions.weight[position]
        live = self.values(live_ids) + self.slot_identity
        staged = []
        for index, (layer, history) in enumerate(zip(self.layers, cache)):
            hidden, new_state = layer.incremental(hidden, live, history)
            staged.append(new_state)
            if index == 0 and after_first_layer is not None:
                after_first_layer()
        return self.logits(hidden[:, -1]), tuple(staged)


def training_layout(device):
    positions = torch.cat((torch.arange(PROMPT_LENGTH, device=device),
                           torch.arange(PROMPT_LENGTH, PROMPT_LENGTH + PREDICTIONS, device=device).repeat_interleave(2)))
    length = len(positions)
    query_indices = torch.arange(PROMPT_LENGTH, length, 2, device=device)
    committed = torch.ones(length, dtype=torch.bool, device=device)
    committed[query_indices] = False
    allowed = (torch.ones((length, length), dtype=torch.bool, device=device).tril() & committed) | torch.eye(
        length, dtype=torch.bool, device=device)
    return positions, query_indices, allowed


def fit(train_rows, val_rows, seed, epochs, device):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = LiveDecoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    positions, query_indices, allowed = training_layout(device)
    tokens, live, targets = train_rows
    val_tokens, val_live, val_targets = val_rows
    best_key, best, selected = None, None, 0
    for epoch in range(epochs):
        model.train()
        for batch in torch.randperm(len(tokens), generator=rng).split(128):
            batch = batch.to(device)
            logits = model.dense(tokens[batch], live[batch], positions, allowed)[:, query_indices]
            loss = F.cross_entropy(logits.flatten(0, 1), targets[batch].flatten())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            predicted = model.dense(val_tokens, val_live, positions, allowed)[:, query_indices]
            accuracy = int((predicted.argmax(-1) == val_targets).sum())
            loss = F.cross_entropy(predicted.flatten(0, 1), val_targets.flatten()).item()
            metric = accuracy, -loss
        if best_key is None or metric > best_key:
            best_key, selected = metric, epoch + 1
            best = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best)
    model.eval()
    return model, {"epoch": selected, "correct_tokens": best_key[0], "tokens": val_targets.numel()}


class LiveWindow:
    def __init__(self, value):
        self.current = 0, value.clone()

    def publish(self, value):
        version, current = self.current
        assert value.shape == current.shape and value.shape[-1] == SLOT_COUNT
        self.current = version + 1, value.clone()


def init_history(model, prompts, live):
    cache = (None,) * len(model.layers)
    for index, token in enumerate(prompts.T):
        _, cache = model.incremental(token, index, live, cache)
    return cache


def max_difference(left, right):
    return (left - right).abs().max().item()


def check_prefix(before, after, length):
    close = [torch.equal(old, new[:, :, :length]) for old_pair, new_pair in zip(before, after)
             for old, new in zip(old_pair, new_pair)]
    assert all(close) and all(pair[0].shape[-2] == length + 1 for pair in after)


def replay(model, committed, chronology, query, latest):
    # Each row reads its recorded side snapshot. The query is the only transient row.
    tokens = torch.cat((committed, query[:, None]), dim=1)
    live = torch.stack((*chronology, latest), dim=1)
    positions = torch.arange(tokens.shape[1], device=tokens.device)
    allowed = positions[:, None] >= positions[None, :]
    return model.dense(tokens, live, positions, allowed)[:, -1]


def choose_slots(mode, fresh, initial):
    if mode == "frozen":
        return initial
    if mode == "perception_frozen":
        return torch.cat((initial[:, :2], fresh[:, 2:]), dim=1)
    if mode == "state_frozen":
        return torch.cat((fresh[:, :2], initial[:, 2:]), dim=1)
    return fresh


@torch.inference_mode()
def generate(model, prompts, input_versions, expected, mode):
    count = prompts.shape[0]
    initial = input_versions[:, 0]
    query = torch.full((count,), QUERY, dtype=torch.long, device=prompts.device)
    cache = init_history(model, prompts, initial)
    committed = prompts.clone()
    snapshots = [initial] * PROMPT_LENGTH
    window = LiveWindow(initial)
    output = []
    errors, counterfactuals, versions = [], [], []
    for step in range(PREDICTIONS):
        old = window.current[1]
        if step:
            window.publish(choose_slots(mode, input_versions[:, step], initial))
        version, snapshot = window.current
        length = committed.shape[1]
        predicted, query_only = model.incremental(query, length, snapshot, cache)
        assert all(pair[0].shape[-2] == length for pair in cache)
        assert all(pair[0].shape[-2] == length + 1 for pair in query_only)  # staged query is discarded
        if mode == "refresh":
            reference = replay(model, committed, snapshots, query, snapshot)
            errors.append(max_difference(predicted, reference))
            if step in (1, 2):
                stale, _ = model.incremental(query, length, old, cache)
                updated_slots = old != snapshot
                by_zone = {"perception": updated_slots[:, :2].any(dim=1), "state": updated_slots[:, 2:].any(dim=1)}
                assert (by_zone["perception"] ^ by_zone["state"]).all()
                for zone, selected in by_zone.items():
                    current, previous = predicted[selected], stale[selected]
                    targets = expected[selected, step]
                    counterfactuals.append({"step": step, "zone": zone, "cases": len(targets),
                                            "correct_fresh": int((current.argmax(-1) == targets).sum()),
                                            "correct_without_this_update": int((previous.argmax(-1) == targets).sum()),
                                            "token_changes": int((previous.argmax(-1) != current.argmax(-1)).sum()),
                                            "logit_max_abs_change": max_difference(current, previous)})
        chosen = predicted.argmax(dim=-1)
        _, committed_cache = model.incremental(chosen, length, snapshot, cache)
        check_prefix(cache, committed_cache, length)
        cache = committed_cache
        committed = torch.cat((committed, chosen[:, None]), dim=-1)
        snapshots.append(snapshot)
        output.append(chosen)
        versions.append(version)
    actual = torch.stack(output, dim=1)
    correct = actual == expected
    return {
        "per_step_correct": correct.sum(dim=0).tolist(), "episodes": count,
        "all_tokens_correct": int(correct.all(dim=1).sum()),
        "route_correct": int(correct[:, :ROUTE_STEPS].sum()), "goal_correct": int(correct[:, ROUTE_STEPS].sum()),
        "recall_expected_first_route_correct": int(correct[:, -1].sum()),
        "recall_committed_first_route_correct": int((actual[:, -1] == actual[:, 0]).sum()),
        "generated": actual.tolist(), "snapshot_versions": versions,
        "committed_history_preserved": True, "replay_logit_error_by_step": errors,
        "same_history_counterfactual": counterfactuals,
    }


@torch.inference_mode()
def check_committed_first_route(model, prompts, versions, free_run):
    """Change one earlier committed token with the same goal, live inputs and later text."""
    actual = torch.tensor(free_run, dtype=torch.long, device=prompts.device)
    query = prompts.new_full((prompts.shape[0],), QUERY)
    assert versions[:, 0].all()  # both first actions are legal
    recalled = {}
    for first in (GO_A, GO_B):
        cache = init_history(model, prompts, versions[:, 0])
        earlier_route = prompts.new_full((prompts.shape[0],), first)
        for step in range(PREDICTIONS - 1):
            token = earlier_route if step == 0 else actual[:, step]
            _, cache = model.incremental(token, PROMPT_LENGTH + step, versions[:, step], cache)
        logits, _ = model.incremental(query, PROMPT_LENGTH + PREDICTIONS - 1, versions[:, -1], cache)
        recalled[first] = logits.argmax(-1)
    return {"cases_per_branch": prompts.shape[0], "recall_a_correct": int((recalled[GO_A] == GO_A).sum()),
            "recall_b_correct": int((recalled[GO_B] == GO_B).sum()),
            "changed_echo": int((recalled[GO_A] != recalled[GO_B]).sum())}


@torch.inference_mode()
def check_midstep(model, prompts, values):
    old, new = values[:, 0], values[:, 1]
    query = prompts.new_full((prompts.shape[0],), QUERY)
    cache = init_history(model, prompts, old)
    window = LiveWindow(old)
    version, pinned = window.current
    expected, _ = model.incremental(query, PROMPT_LENGTH, old, cache)
    interrupted, _ = model.incremental(query, PROMPT_LENGTH, pinned, cache, lambda: window.publish(new))
    assert max_difference(expected, interrupted) == 0
    picked = interrupted.argmax(-1)
    _, committed = model.incremental(picked, PROMPT_LENGTH, pinned, cache)
    check_prefix(cache, committed, PROMPT_LENGTH)
    new_version, new_values = window.current
    assert new_version == version + 1 and torch.equal(new_values, new)
    next_actual, _ = model.incremental(query, PROMPT_LENGTH + 1, new_values, committed)
    committed_tokens = torch.cat((prompts, picked[:, None]), dim=1)
    next_reference = replay(model, committed_tokens, [old] * PROMPT_LENGTH + [pinned], query, new)
    return {"prediction_version": version, "next_prediction_version": new_version,
            "in_flight_change_max_error": max_difference(expected, interrupted),
            "following_step_replay_error": max_difference(next_actual, next_reference)}


@torch.inference_mode()
def check_no_future_target_leakage(model, data, device):
    tokens, live, _ = (part[:16] for part in data)
    positions, query_indices, visible = training_layout(device)
    original = model.dense(tokens, live, positions, visible)[:, query_indices]
    errors = []
    for step, query_index in enumerate(query_indices):
        changed = tokens.clone()
        changed[:, query_indices[step:] + 1] = BOS
        modified = model.dense(changed, live, positions, visible)[:, query_index]
        errors.append(max_difference(original[:, step], modified))
    return max(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cases = controlled_cases()
    used = set(cases)
    train = random_cases(4096, 5521, used)
    validation = random_cases(512, 5522, used)
    train_rows = encode_training_rows(train, device)
    val_rows = encode_training_rows(validation, device)
    prompts = torch.tensor([case.prompt() for case in cases], device=device)
    values = torch.tensor([[slots(*snap) for snap in case.sequence] for case in cases], device=device)
    expected = torch.tensor([case.expected() for case in cases], device=device)
    runs = []
    start = time.perf_counter()
    for seed in SEEDS:
        model, selected = fit(train_rows, val_rows, seed, args.epochs, device)
        leak_check = check_no_future_target_leakage(model, val_rows, device)
        assert leak_check < ATOL
        modes = {mode: generate(model, prompts, values, expected, mode)
                 for mode in ("refresh", "frozen", "perception_frozen", "state_frozen")}
        error = max(modes["refresh"]["replay_logit_error_by_step"])
        in_flight = check_midstep(model, prompts, values)
        assert error < ATOL and in_flight["following_step_replay_error"] < ATOL
        earlier_route = check_committed_first_route(model, prompts, values, modes["refresh"]["generated"])
        runs.append({"seed": seed, "validation_selection": selected, "modes": modes,
                     "midstep_update": in_flight, "earlier_route_counterfactual": earlier_route,
                     "future_target_leakage_check": leak_check})
        print(f"Seed {seed}, epoch {selected['epoch']}, refreshed episodes "
              f"{modes['refresh']['all_tokens_correct']}/{len(cases)}, echo changes {earlier_route['changed_echo']}, "
              f"max replay error {error:.2e}", flush=True)
    report = {
        "scope": "Synthetic discrete next-token prediction; controlled updates and one-process mid-step injection.",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch": torch.__version__, "layers": LAYERS, "heads": HEADS, "width": WIDTH,
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "perception_slots": 2, "state_slots": 2, "train_cases": len(train), "validation_cases": len(validation),
        "controlled_cases": len(cases), "route_steps": ROUTE_STEPS, "epochs": args.epochs, "seeds": SEEDS, "atol": ATOL,
        "tokens_by_id": ["BOS", "QUERY", "PREFER_A", "PREFER_B", "GO_A", "GO_B", "WAIT", *[f"JOB_{i}" for i in range(JOB_COUNT)]],
        "test_fixtures": [{"job": ep.job, "preference": ep.preference, "perception_state_versions": ep.sequence,
                           "expected_tokens": ep.expected()} for ep in cases],
        "runs": runs, "seconds": time.perf_counter() - start,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (ROOT / "live_token_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
