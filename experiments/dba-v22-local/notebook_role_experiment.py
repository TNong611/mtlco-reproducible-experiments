"""Measure persistent DBA rule retrieval and supersession in a disposable memory home."""

import argparse
from collections import Counter
from datetime import UTC, datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time


RULES = (
    ("permit-alder", 2), ("permit-birch", 0), ("permit-cedar", 3),
    ("permit-dogwood", 1), ("permit-elm", 3), ("permit-fir", 1),
    ("permit-hawthorn", 2), ("permit-juniper", 0), ("permit-larch", 1),
    ("permit-maple", 2), ("permit-poplar", 0), ("permit-willow", 3),
)
PASSAGE = ("neither gate", "gate A only", "gate B only", "both gates")
NOISE_BETWEEN = 72
NOISE_AFTER = 48
MASK = re.compile(r"\ballowed_mask=([0-3])\b")
SEED_JS = """
import { readFileSync } from 'node:fs';
import { createPendingEvent, completeEvent } from __EVENTS__;
import { addFact } from __CATALOG__;

const [homeOption, home, inputFile] = process.argv.slice(2);
if (homeOption !== '--home' || home !== process.env.DSH_MEMORY_HOME) {
  throw new Error('An explicit matching fixture home is required');
}
const rows = JSON.parse(readFileSync(inputFile, 'utf8'));
for (const {id, quote, observed_at, fact} of rows) {
  const user = quote;
  createPendingEvent(home, {id, user, at: observed_at, session_id: 'notebook-role-fixture'});
  completeEvent(home, id, {user, assistant: 'Recorded in the fixture.'});
  if (fact) await addFact(home, fact);
}
console.log(JSON.stringify({count: rows.length}));
"""


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def timestamp(year, month, day_offset):
    value = datetime(year, month, 1, tzinfo=UTC) + timedelta(days=day_offset)
    return value.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def run_node(node, workdir, home, entry, *args):
    env = {**os.environ, "DSH_MEMORY_HOME": str(home)}
    started = time.perf_counter()
    command = [node, str(entry), *args]
    with subprocess.Popen(command, cwd=workdir, env=env, text=True, encoding="utf-8",
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
        try:
            stdout, stderr = child.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            child.kill()
            child.communicate()
            raise
    if child.returncode:
        raise RuntimeError(f"{entry.name} {args[0]} exited {child.returncode}\n{stderr or stdout}")
    return json.loads(stdout), {"pid": child.pid, "elapsed_ms": round(1000 * (time.perf_counter() - started), 2)}


def rule_version(key, mask, index, corrected):
    version = 2 if corrected else 1
    claim = f"{key} grants passage through {PASSAGE[mask]} (allowed_mask={mask})."
    quote = f"{'Correction' if corrected else 'Constraint'}: {key} policy must grant passage through {PASSAGE[mask]} (allowed_mask={mask})."
    observed_at = timestamp(2025, 7, index) if corrected else timestamp(2024, 1, index)
    event_id = f"event-{key}-v{version}"
    fact = {
        "id": f"{key}-v{version}", "key": key, "claim": claim, "kind": "constraint", "status": "active",
        "source": {"event_id": event_id, "role": "user", "quote": quote},
        "supersedes": [f"{key}-v1"] if corrected else [], "observed_at": observed_at,
    }
    return {"id": event_id, "quote": quote, "observed_at": observed_at}, fact


def noise_records(start, count, year, month):
    rows = []
    for offset in range(count):
        serial = start + offset
        key = f"inventory-crate-{serial:03d}"
        quote = f"The survey logged {key} on shelf {serial % 17 + 1} in the specimen collection."
        event_id = f"event-{key}"
        observed_at = timestamp(year, month, offset)
        fact = {"id": key, "key": key, "claim": quote, "kind": "result", "status": "active",
                "source": {"event_id": event_id, "role": "user", "quote": quote},
                "supersedes": [], "observed_at": observed_at}
        rows.append({"id": event_id, "quote": quote, "observed_at": observed_at, "fact": fact})
    return rows


def parse_mask(row):
    match = MASK.search(row["claim"]) if row else None
    return int(match[1]) if match else None


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(package, node, workdir):
    entry = package / "bin" / "cli.mjs"
    if not entry.is_file():
        raise FileNotFoundError(entry)
    home = workdir / "memory"
    payload = workdir / "fixture-input.json"
    helper = workdir / "seed.mjs"
    helper.write_text(SEED_JS.replace("__EVENTS__", json.dumps((package / "src" / "events.mjs").as_uri()))
                      .replace("__CATALOG__", json.dumps((package / "src" / "catalog.mjs").as_uri())), encoding="utf-8")

    def cli(command, *args):
        return run_node(node, workdir, home, entry, command, "--home", str(home), "--json", *args)

    def seed(rows):
        write_json(payload, rows)
        outcome, _ = run_node(node, workdir, home, helper, "--home", str(home), str(payload))
        if outcome["count"] != len(rows):
            raise RuntimeError("Fixture seeder count differs from the request")

    def review_versions(versions):
        seed([event for event, _ in versions])
        pending, _ = cli("candidates")
        by_event = {candidate["event_id"]: candidate for candidate in pending["candidates"]}
        reviews = {}
        for event, fact in versions:
            candidate = by_event[event["id"]]
            expected_kind = "correction" if fact["supersedes"] else "constraint"
            if candidate["quote"] != event["quote"] or candidate["kind"] != expected_kind:
                raise RuntimeError(f"Unexpected mined evidence for {fact['id']}")
            write_json(payload, {"candidate_id": candidate["id"], "decision": "accept", "fact": fact,
                                 "reason": "Fixture acceptance of the exact archived policy statement."})
            response, process = cli("review", "--input", str(payload))
            if response["review"]["state"] != "accepted" or response["fact"] != fact:
                raise RuntimeError(f"CLI review did not accept {fact['id']}")
            reviews[fact["id"]] = process["pid"]
        return reviews

    cli("init")
    old = [rule_version(key, mask ^ 3, i, False) for i, (key, mask) in enumerate(RULES)]
    latest = [rule_version(key, mask, i, True) for i, (key, mask) in enumerate(RULES)]
    reviews = review_versions(old)
    seed(noise_records(0, NOISE_BETWEEN, 2024, 4))
    baseline = {key: cli("facts", key) for key, _ in RULES}
    reviews.update(review_versions(latest))
    seed(noise_records(NOISE_BETWEEN, NOISE_AFTER, 2026, 4))

    catalog = home / "catalog.json"
    journal = home / "reviews-v1.json"
    digests = {file.name: file_digest(file) for file in (catalog, journal)}
    default_rows, default_process = cli("facts")
    all_rows, history_process = cli("facts", "--history")
    journal_view, journal_process = cli("candidates", "--history")
    default_ids = {row["id"] for row in default_rows}
    rules = []
    for index, (key, expected_mask) in enumerate(RULES):
        _, before = old[index]
        _, after = latest[index]
        prior_mask = expected_mask ^ 3
        baseline_rows, baseline_process = baseline[key]
        active_rows, active_process = cli("facts", key)
        historical_rows, audit_process = cli("facts", key, "--history")
        recall, recall_process = cli("recall", key, "--top-k", "5")
        archived, archive_process = cli("event", "--id", before["source"]["event_id"])
        active = active_rows[0] if active_rows else None
        historical_by_id = {row["id"]: row for row in historical_rows}
        historical_old = historical_by_id.get(before["id"], {})
        historical_new = historical_by_id.get(after["id"], {})
        retrieved_mask = parse_mask(active)
        audited_prior_mask = parse_mask(historical_old)
        recall_sources = [hit["source"] for hit in recall["hits"]]
        checks = {
            "prior_was_active_before_correction": len(baseline_rows) == 1
                and baseline_rows[0]["id"] == before["id"] and baseline_rows[0]["effective_status"] == "active"
                and parse_mask(baseline_rows[0]) == prior_mask,
            "current_active_only": len(active_rows) == 1 and active["id"] == after["id"]
                and active["effective_status"] == "active" and retrieved_mask == expected_mask,
            "prior_excluded_from_default_facts": before["id"] not in default_ids
                and all(row["id"] != before["id"] for row in active_rows),
            "history_has_active_and_superseded": set(historical_by_id) == {before["id"], after["id"]}
                and historical_old.get("effective_status") == "superseded" and audited_prior_mask == prior_mask
                and historical_new.get("effective_status") == "active" and historical_new.get("supersedes") == [before["id"]],
            "prior_evidence_still_available": archived["status"] == "complete"
                and before["source"]["quote"] in archived["user"],
            "general_recall_prioritizes_active_catalog_fact": bool(recall_sources)
                and recall_sources[0] == f"fact/{after['id']}" and f"fact/{before['id']}" not in recall_sources
                and not recall["degraded"],
        }
        rules.append({
            "key": key, "expected_mask": expected_mask, "retrieved_mask": retrieved_mask,
            "prior_mask": prior_mask, "audited_prior_mask": audited_prior_mask,
            "expected_fact_id": after["id"], "retrieved_fact_id": active["id"] if active else None,
            "retrieved_status": active["effective_status"] if active else None,
            "retrieved_claim": active["claim"] if active else None,
            "prior_fact_id": before["id"], "audited_prior_status": historical_old.get("effective_status"),
            "synthetic_observed_dates": {"prior": before["observed_at"], "corrected": after["observed_at"]},
            "prior_source_event_id": before["source"]["event_id"],
            "correction_source_event_id": after["source"]["event_id"],
            "default_fact_ids_for_key": [row["id"] for row in active_rows],
            "history": [{"id": row["id"], "status": row["effective_status"], "supersedes": row["supersedes"]}
                        for row in historical_rows],
            "recall_sources": recall_sources,
            "prior_passage_in_general_recall": f"event/{archived['id']}" in recall_sources,
            "processes": {"prior_review_pid": reviews[before["id"]], "prior_read": baseline_process,
                          "correction_review_pid": reviews[after["id"]], "active_read": active_process,
                          "audited_read": audit_process, "recall": recall_process, "archived_evidence": archive_process},
            "checks": checks,
        })

    noise_count = sum(row["key"].startswith("inventory-crate-") for row in default_rows)
    checks = {
        "unrelated_records_persisted": noise_count == NOISE_BETWEEN + NOISE_AFTER,
        "catalog_counts": len(default_rows) == len(RULES) + noise_count
            and len(all_rows) == 2 * len(RULES) + noise_count,
        "review_journal_accepted_all_rule_versions": journal_view["counts"]["accepted"] == 2 * len(RULES)
            and journal_view["counts"]["pending"] == 0 and not journal_view["errors"],
        "read_processes_left_catalog_and_review_journal_intact": all(
            file_digest(file) == digests[file.name] for file in (catalog, journal)
        ),
        "all_rule_checks_passed": all(all(rule["checks"].values()) for rule in rules),
    }
    return {
        "experiment": "DBA notebook persistent passage rules", "cli": "dsh-memory-dba/bin/cli.mjs",
        "fixture": {"scope": "temporary memory home with synthetic evidence; removed after the run",
                    "query_method": "separate CLI process per exact policy key",
                    "allowed_mask_bits": {"0": "gate A", "1": "gate B"},
                    "write_path": "real CLI candidate mining and review with scripted accepts for rules; evidence-checked addFact for unrelated records",
                    "old_and_corrected_dates": "synthetic observation times; process exits are real; no wait across the recorded date span"},
        "counts": {"rules": len(rules), "per_expected_mask": dict(sorted(Counter(mask for _, mask in RULES).items())),
                   "unrelated_before_correction": NOISE_BETWEEN, "unrelated_after_correction": NOISE_AFTER,
                   "unrelated_persisted": noise_count, "default_facts": len(default_rows), "history_facts": len(all_rows),
                   "reviews": journal_view["counts"],
                   "active_masks_correct": sum(rule["retrieved_mask"] == rule["expected_mask"] for rule in rules),
                   "prior_masks_audited": sum(rule["audited_prior_mask"] == rule["prior_mask"] for rule in rules),
                   "raw_prior_archive_in_general_recall": sum(rule["prior_passage_in_general_recall"] for rule in rules)},
        "all_rows_cli_processes": {"default": default_process, "history": history_process, "review_journal": journal_process},
        "disk_sha256": digests, "checks": checks, "passed": all(checks.values()), "rules": rules,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", type=Path,
                        default=Path(__file__).resolve().parents[2] / "vendor" / "dsh-memory-dba")
    args = parser.parse_args()
    node = shutil.which("node")
    if node is None:
        raise SystemExit("The experiment requires a local Node.js executable on PATH")
    with tempfile.TemporaryDirectory(prefix="dba-notebook-role-") as temporary:
        result = measure(args.package_root.resolve(), node, Path(temporary).resolve())
    output = Path(__file__).resolve().with_name("notebook_role_results.json")
    write_json(output, result)
    print(json.dumps({"output": str(output), **result["counts"], "passed": result["passed"]}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
