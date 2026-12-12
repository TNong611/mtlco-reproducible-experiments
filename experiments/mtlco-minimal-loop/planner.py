"""CPU goal selection with four live DMST slots and an isolated Notebook fixture."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile

import torch
from torch import nn
from torch.nn import functional as F


PUBLIC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PUBLIC / "experiments" / "dba-v22-local"))
try:
    from live_token_experiment import DecoderLayer, SLOT_COUNT, WIDTH
    import notebook_role_experiment as notebook
finally:
    sys.path.pop(0)


DIM = 12
FIXTURE = {"allow-a": 1, "allow-b": 2, "allow-both": 3}
# Independent A/B permission bits. The request is another input, never merged
# with permissions by the adapter.
RULES = torch.tensor([[1., -1.], [-1., 1.], [1., 1.]]).repeat(1, DIM // 2)
REQUESTS = RULES[:2].clone()


def encode_request(target: int) -> torch.Tensor:
    if target not in (0, 1):
        raise ValueError("request must be 0 (A) or 1 (B)")
    return REQUESTS[target].clone()


class _Notebook:
    def __init__(self, package: Path, run_dir: Path):
        self.node = shutil.which("node")
        if not self.node:
            raise FileNotFoundError("Notebook requires node on PATH")
        self.entry = package / "bin" / "cli.mjs"
        if not self.entry.is_file():
            raise FileNotFoundError(self.entry)
        run_dir.mkdir(parents=True, exist_ok=True)
        self.work = Path(tempfile.mkdtemp(dir=run_dir, prefix="notebook-"))
        self.home = self.work / "memory"
        self._cli("init")
        # Public fixture helper archives the quote and calls the vendor's
        # evidence-checked addFact. These synthetic writes bypass human review.
        helper = self.work / "seed.mjs"
        seed = notebook.SEED_JS
        for field, name in (("__EVENTS__", "events"), ("__CATALOG__", "catalog")):
            seed = seed.replace(field, json.dumps((package / "src" / (name + ".mjs")).as_uri()))
        helper.write_text(seed, encoding="utf-8")
        rows = []
        for current in (False, True):
            for index, (key, mask) in enumerate(FIXTURE.items()):
                event, fact = notebook.rule_version(key, mask if current else mask ^ 3, index, current)
                rows.append({**event, "fact": fact})
        payload = self.work / "fixture.json"
        notebook.write_json(payload, rows)
        outcome, _ = notebook.run_node(self.node, self.work, self.home, helper,
                                       "--home", str(self.home), str(payload))
        if outcome["count"] != len(rows):
            raise RuntimeError("Incomplete Notebook fixture")
        history, _ = self._cli("facts", "--history")
        by_id = {fact["id"]: fact for fact in history}
        for key in FIXTURE:
            prior, latest = by_id[key + "-v1"], by_id[key + "-v2"]
            if (prior["effective_status"] != "superseded" or latest["effective_status"] != "active"
                    or latest["supersedes"] != [prior["id"]]):
                raise RuntimeError(f"Notebook supersession failed for {key}")

    def _cli(self, command, *args):
        return notebook.run_node(self.node, self.work, self.home, self.entry,
                                 command, "--home", str(self.home), "--json", *args)

    def lookup(self, key: str) -> tuple[torch.Tensor, dict]:
        if key not in FIXTURE:
            raise KeyError(key)
        rows, process = self._cli("facts", key)
        matches = [fact for fact in rows if fact["key"] == key]
        if len(matches) != 1 or matches[0]["effective_status"] != "active":
            raise RuntimeError(f"No unique active fact for {key}")
        fact = matches[0]
        mask = notebook.parse_mask(fact)
        if mask not in (1, 2, 3):
            raise RuntimeError(f"No usable permission in {fact['id']}")
        return RULES[mask - 1].clone(), {
            "key": key, "fact_id": fact["id"], "allowed_mask": mask,
            "supersedes": fact["supersedes"], "event_id": fact["source"]["event_id"], **process,
        }


def start_notebook(package: Path, run_dir: Path) -> _Notebook:
    return _Notebook(package.resolve(), run_dir.resolve())


class _Planner(nn.Module):
    """One committed goal token and one query. Only the query sees live slots."""

    def __init__(self):
        super().__init__()
        self.history = nn.Linear(DIM, WIDTH)
        self.query = nn.Linear(2 * DIM, WIDTH)
        self.slots = nn.Linear(DIM, WIDTH)
        self.roles = nn.Parameter(torch.randn(SLOT_COUNT, WIDTH) * 0.2)
        self.layer = DecoderLayer()
        self.head = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2))
        self.readback = nn.Linear(WIDTH, DIM)
        self.register_buffer("previous", torch.zeros(1, DIM), persistent=False)

    def forward(self, live, rule, request, previous):
        # Incremental attention retains just the previous goal K/V, without
        # carrying over the previous perception, state, or rejected proposals.
        query = self.query(torch.cat((rule, request), dim=-1)).unsqueeze(1)
        slots = self.slots(F.normalize(live, dim=-1)) + self.roles
        _, history = self.layer.incremental(
            self.history(F.normalize(previous, dim=-1)).unsqueeze(1), slots[:, :0], None)
        hidden, _ = self.layer.incremental(query, slots, history)
        return self.head(hidden[:, 0]), self.readback(hidden[:, 0])

    @torch.no_grad()
    def plan(self, perception, state, rule, request, goal_codes) -> torch.Tensor:
        if (perception.shape != (2, DIM) or state.shape != (2, DIM)
                or rule.shape != (DIM,) or request.shape != (DIM,) or goal_codes.shape != (2, DIM)):
            raise ValueError("Expected P/S [2,12], rule/request [12] and goal codes [2,12]")
        live = torch.cat((perception, state)).unsqueeze(0)
        logits, _ = self(live, rule[None], request[None], self.previous)
        return logits.softmax(-1) @ goal_codes

    @torch.no_grad()
    def commit(self, output):
        if output.shape != (1, DIM):
            raise ValueError("Expected one accepted goal [1,12]")
        self.previous.copy_(output)

    @torch.no_grad()
    def reset(self):
        self.previous.zero_()


def _batch(repeats, noise):
    # All six rule/request pairs, including both conflicting requests.
    rule = RULES.repeat_interleave(2, 0).repeat(repeats, 1)
    request = REQUESTS.repeat(3 * repeats, 1)
    labels = torch.tensor([0, 0, 1, 1, 0, 1]).repeat(repeats)
    n = labels.numel()
    live = torch.randn(n, SLOT_COUNT, DIM) * torch.rand(n, SLOT_COUNT, 1) * 4
    previous = torch.randn(n, DIM) * (torch.rand(n, 1) > 0.25)
    return (live, rule + noise * torch.randn_like(rule),
            request + noise * torch.randn_like(request), previous), labels


def fit_planner(seed: int) -> tuple[_Planner, dict]:
    torch.set_num_threads(1)
    steps = 120
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        model = _Planner()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
        for _ in range(steps):
            inputs, labels = _batch(12, 0.07)
            logits, readback = model(*inputs)
            # Permission determines the desired goal. An auxiliary reconstruction
            # objective encourages the shared attention layer to read live inputs.
            summary = F.normalize(inputs[0], dim=-1).mean(1)
            loss = F.cross_entropy(logits, labels) + F.mse_loss(readback, summary)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            inputs, labels = _batch(128, 0.07)
            logits, readback = model(*inputs)
            correct = logits.argmax(-1) == labels
            summary = F.normalize(inputs[0], dim=-1).mean(1)
            stats = {
                "seed": seed, "steps": steps, "parameters": sum(p.numel() for p in model.parameters()),
                "live_slots": SLOT_COUNT, "committed_goals": 1,
                "validation_n": labels.numel(), "accuracy": correct.float().mean().item(),
                "accuracy_by_rule_request": correct.view(-1, 6).float().mean(0).tolist(),
                "rule_request_order": ["A/A", "A/B", "B/A", "B/B", "both/A", "both/B"],
                "summary_mse": F.mse_loss(readback, summary).item(),
                "zero_summary_mse": summary.square().mean().item(),
                "scope": "Six known permission/request pairs with fresh noise and synthetic P/S and history. "
                         "P/S reconstruction is auxiliary. Goal supervision depends on permission and request only.",
            }
    return model, stats
