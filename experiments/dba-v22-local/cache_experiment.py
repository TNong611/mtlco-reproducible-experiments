"""Exercise round-start reads and historical KV in a tiny two-layer model."""

import json
import math
from pathlib import Path

import torch


SEED = 2208
WIDTH = 8
TOLERANCE = 1e-12
# Slots 0–2 are an observation ring; slot 3 holds the final query.
ROUNDS = (
    ((0, "obs-A"), (1, "obs-B")),
    ((2, "obs-C"),),
    ((0, "obs-D"), (1, "obs-E")),
    ((2, "obs-F"),),
    ((0, "obs-G"),),
    ((3, "query"),),
)


def incremental(inputs, layers):
    """Pin committed KV at round start, stage writes, then publish together."""
    caches = [{} for _ in layers]
    outputs = []
    for writes in ROUNDS:
        snapshot = [tuple(cache.values()) for cache in caches]
        pending = [{} for _ in layers]
        for slot, _ in writes:
            hidden = inputs[len(outputs)]
            for layer, (wq, wk, wv, wo) in enumerate(layers):
                q, k, v = hidden @ wq, hidden @ wk, hidden @ wv
                keys, values = zip(*(*snapshot[layer], (k, v)))
                scores = torch.stack(keys) @ q / math.sqrt(WIDTH)
                hidden = hidden + scores.softmax(0) @ torch.stack(values) @ wo
                pending[layer][slot] = (k, v)
            outputs.append(hidden)
        for cache, staged in zip(caches, pending):
            cache.update(staged)
    return torch.stack(outputs)


def log_mask(log):
    """Derive each row from prior commits, without maintaining a slot cache."""
    mask = torch.eye(len(log), dtype=torch.bool)
    for query, (query_round, _, _) in enumerate(log):
        seen_slots = set()
        for key in range(query - 1, -1, -1):
            key_round, key_slot, _ = log[key]
            if key_round < query_round and key_slot not in seen_slots:
                mask[query, key] = True
                seen_slots.add(key_slot)
    return mask


def dense(inputs, layers, mask):
    """Recompute both layers as full attention matrices under a fixed mask."""
    hidden = inputs
    for wq, wk, wv, wo in layers:
        scores = (hidden @ wq) @ (hidden @ wk).T / math.sqrt(WIDTH)
        weights = scores.masked_fill(~mask, -torch.inf).softmax(dim=1)
        hidden = hidden + weights @ (hidden @ wv) @ wo
    return hidden


def max_error(left, right):
    return (left - right).abs().max().item()


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    log = [(round_id, slot, name) for round_id, writes in enumerate(ROUNDS, 1)
           for slot, name in writes]
    names = [name for _, _, name in log]
    inputs = torch.randn((len(log), WIDTH), generator=generator, dtype=torch.float64)
    layers = tuple(
        tuple(torch.randn((WIDTH, WIDTH), generator=generator, dtype=torch.float64)
              / math.sqrt(WIDTH) for _ in range(4))
        for _ in range(2)
    )

    mask = log_mask(log)
    cached = incremental(inputs, layers)
    replay = dense(inputs, layers, mask)
    torch.testing.assert_close(cached, replay, atol=TOLERANCE, rtol=0)

    # The query occupies an empty slot, so both methods use the same token set
    # for its immediate read. Recomputing old positions changes their KV.
    active = mask[-1].nonzero(as_tuple=True)[0]
    current_inputs = inputs[active]
    bidirectional = torch.ones((len(active), len(active)), dtype=torch.bool)
    current_snapshot = dense(current_inputs, layers, bidirectional)[-1]
    snapshot_error = max_error(cached[-1], current_snapshot)
    assert snapshot_error > TOLERANCE

    # Alter an overwritten observation without changing any surviving inputs.
    changed = inputs.clone()
    changed[0, 0] += 2.0
    changed_cached = incremental(changed, layers)
    changed_replay = dense(changed, layers, mask)
    changed_snapshot = dense(changed[active], layers, bidirectional)[-1]
    torch.testing.assert_close(changed_cached, changed_replay, atol=TOLERANCE, rtol=0)
    same_round_change = max_error(cached[1], changed_cached[1])
    retained_change = max_error(cached[names.index("obs-E")],
                                changed_cached[names.index("obs-E")])
    historical_change = max_error(cached[-1], changed_cached[-1])
    snapshot_change = max_error(current_snapshot, changed_snapshot)
    assert same_round_change == 0.0
    assert retained_change > TOLERANCE
    assert historical_change > TOLERANCE
    assert snapshot_change == 0.0

    steps = []
    for index, (round_id, slot, name) in enumerate(log):
        read = mask[index].nonzero(as_tuple=True)[0].tolist()
        history = [key for key in read if key != index]
        evicted = [names[key] for key in history if log[key][1] == slot]
        steps.append({
            "round": round_id,
            "token": name,
            "write_slot": slot,
            "round_start_history": [names[key] for key in history],
            "evicted_on_commit": evicted[0] if evicted else None,
            "incremental_vs_replay_max_abs_error": max_error(cached[index], replay[index]),
        })

    result = {
        "config": {
            "torch": str(torch.__version__),
            "device": str(inputs.device),
            "dtype": str(inputs.dtype),
            "seed": SEED,
            "layers": len(layers),
            "width": WIDTH,
            "absolute_tolerance": TOLERANCE,
        },
        "snapshot_rule": (
            "Each token reads all round-start committed KV plus itself. Old slot "
            "versions remain visible throughout the round. Writes publish together "
            "after all round outputs, and retained tokens keep their original layer KV."
        ),
        "steps": steps,
        "incremental_vs_replay_max_abs_error": max_error(cached, replay),
        "perturbed_incremental_vs_replay_max_abs_error": max_error(changed_cached, changed_replay),
        "counterexample": {
            "final_query_tokens": [names[index] for index in active.tolist()],
            "historical_vs_bidirectional_snapshot_max_abs_difference": snapshot_error,
            "perturbation": "Increase feature 0 of overwritten obs-A by 2.0.",
            "same_round_obs_B_max_abs_change": same_round_change,
            "retained_obs_E_at_commit_max_abs_change": retained_change,
            "final_historical_query_max_abs_change": historical_change,
            "final_bidirectional_snapshot_query_max_abs_change": snapshot_change,
        },
        "scope": (
            "One CPU process with synchronous staged publication and recorded slot "
            "choices. Measures attention semantics only. Production concurrency, "
            "in-flight reclamation, trained-model quality and performance are unmeasured."
        ),
    }
    output_path = Path(__file__).with_name("cache_results.json")
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(output_path)
    print(json.dumps(result["counterexample"], indent=2))


if __name__ == "__main__":
    main()
