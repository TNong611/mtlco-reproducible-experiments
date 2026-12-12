"""Compare two interpretations of DBA V2.2 §5.1 using virtual milliseconds."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform


TTL_MS = 100
ACCEPT = "accept"
EXPIRED = "expired"
WRONG_REVISION = "wrong_revision"
BELOW_WATERMARK = "at_or_below_watermark"


@dataclass(frozen=True)
class Policy:
    use_inherited_history: bool
    enforce_watermark: bool


POLICIES = {
    "historical_min_revision": Policy(True, False),
    "historical_min_revision_watermark": Policy(True, True),
    "required_dynamic_revision": Policy(False, False),
    "required_dynamic_revision_watermark": Policy(False, True),
}


@dataclass(frozen=True)
class Packet:
    revision: int
    sequence: int
    camera_ms: int
    lidar_ms: int
    inherited_history_ms: int
    requested_ms: int
    completed_ms: int

    @property
    def required_dynamic_anchor_ms(self):
        return min(self.camera_ms, self.lidar_ms)

    @property
    def historical_anchor_ms(self):
        return min(self.inherited_history_ms, self.required_dynamic_anchor_ms)


@dataclass(frozen=True)
class Delivery:
    label: str
    arrival_ms: int
    packet: Packet
    expected: str


@dataclass(frozen=True)
class TargetChange:
    time_ms: int
    new_revision: int


def decide(policy, packet, arrival_ms, active_revision, watermark):
    if packet.revision != active_revision:
        return WRONG_REVISION
    anchor = (
        packet.historical_anchor_ms
        if policy.use_inherited_history
        else packet.required_dynamic_anchor_ms
    )
    if arrival_ms - anchor > TTL_MS:
        return EXPIRED
    if policy.enforce_watermark and packet.sequence <= watermark:
        return BELOW_WATERMARK
    return ACCEPT


def scenarios():
    def delivery(label, expected, revision, sequence, samples, times, *, history=0):
        camera_ms, lidar_ms = samples
        requested_ms, completed_ms, arrival_ms = times
        packet = Packet(revision, sequence, camera_ms, lidar_ms, history,
                        requested_ms, completed_ms)
        return Delivery(label, arrival_ms, packet, expected)

    ordered_packet = delivery("newer_result", ACCEPT, 1, 2, (20, 22), (23, 25, 30))
    return {
        "live_refresh_with_inherited_history": [
            delivery("first_update", ACCEPT, 1, 1, (10, 12), (13, 14, 15)),
            delivery("update_at_68", ACCEPT, 1, 2, (60, 62), (64, 67, 68)),
            delivery("update_at_122", ACCEPT, 1, 3, (115, 117), (118, 120, 122)),
            delivery("update_at_185", ACCEPT, 1, 4, (176, 177), (178, 182, 185)),
            delivery("update_at_246", ACCEPT, 1, 5, (239, 241), (242, 245, 246)),
        ],
        "lidar_stops_camera_and_inference_continue": [
            delivery("both_sensors_initially_fresh", ACCEPT, 1, 1, (30, 35), (36, 39, 40)),
            delivery("camera_remains_live", ACCEPT, 1, 2, (85, 35), (86, 88, 90)),
            delivery("last_lidar_sample_age_99", ACCEPT, 1, 3, (128, 35), (129, 132, 134)),
            delivery("last_lidar_sample_age_100", ACCEPT, 1, 4, (132, 35), (133, 134, 135)),
            delivery("last_lidar_sample_age_101", EXPIRED, 1, 5, (133, 35), (134, 135, 136)),
            delivery("new_inference_from_stale_lidar", EXPIRED, 1, 6, (160, 35), (160, 161, 162)),
        ],
        "reordering_and_exact_replay_within_ttl": [
            ordered_packet,
            delivery("older_result_delivered_late", BELOW_WATERMARK, 1, 1,
                     (10, 12), (13, 20, 40)),
            Delivery("exact_replay_of_newer_result", 45, ordered_packet.packet, BELOW_WATERMARK),
            delivery("next_result", ACCEPT, 1, 3, (44, 45), (46, 47, 48)),
        ],
        "target_revision_changes_while_old_jobs_are_in_flight": [
            delivery("old_target_initial_result", ACCEPT, 1, 1, (5, 8), (9, 11, 12)),
            TargetChange(40, 2),
            delivery("old_target_result_before_any_new_result", WRONG_REVISION, 1, 2,
                     (25, 26), (27, 50, 51)),
            delivery("new_target_can_restart_sequence", ACCEPT, 2, 1,
                     (41, 42), (43, 53, 54)),
            delivery("old_target_result_after_new_result", WRONG_REVISION, 1, 3,
                     (33, 34), (36, 58, 59)),
        ],
        "slow_computation_and_slow_delivery_on_current_target": [
            delivery("total_age_99", ACCEPT, 1, 1, (200, 202), (203, 299, 299), history=200),
            delivery("total_age_100", ACCEPT, 1, 2, (240, 241), (243, 340, 340), history=200),
            delivery("late_at_computation_completion", EXPIRED, 1, 3,
                     (280, 281), (283, 381, 381), history=200),
            delivery("expires_while_in_transit", EXPIRED, 1, 4,
                     (320, 321), (323, 400, 421), history=200),
        ],
        "expired_higher_sequence_cannot_advance_watermark": [
            delivery("higher_sequence_used_older_cached_samples", EXPIRED, 1, 2,
                     (0, 0), (40, 100, 101)),
            delivery("lower_sequence_still_fresh", ACCEPT, 1, 1, (35, 37), (38, 97, 102)),
        ],
    }


def run_scenario(events, policy):
    active_revision = 1
    watermark = 0
    previous_time = -1
    rows = []
    for event in events:
        if isinstance(event, TargetChange):
            assert event.time_ms >= previous_time
            assert event.new_revision > active_revision
            previous_time = event.time_ms
            active_revision = event.new_revision
            watermark = 0
            continue

        packet = event.packet
        assert event.arrival_ms >= previous_time
        assert max(packet.camera_ms, packet.lidar_ms, packet.inherited_history_ms) <= packet.requested_ms
        assert packet.requested_ms <= packet.completed_ms <= event.arrival_ms
        previous_time = event.arrival_ms
        before = watermark
        actual = decide(policy, packet, event.arrival_ms, active_revision, before)
        if policy.enforce_watermark and actual == ACCEPT:
            watermark = packet.sequence

        rows.append({
            "event": event.label,
            "arrival_ms": event.arrival_ms,
            "packet": asdict(packet),
            "historical_age_ms": event.arrival_ms - packet.historical_anchor_ms,
            "required_dynamic_age_ms": event.arrival_ms - packet.required_dynamic_anchor_ms,
            "active_revision": active_revision,
            "watermark_before": before if policy.enforce_watermark else None,
            "watermark_after": watermark if policy.enforce_watermark else None,
            "expected": event.expected,
            "actual": actual,
        })
    return rows


def count_decisions(rows):
    counts = Counter({"correct_accept": 0, "correct_reject": 0,
                      "false_reject": 0, "false_accept": 0, "wrong_reject_reason": 0})
    for row in rows:
        expected, actual = row["expected"], row["actual"]
        if expected == ACCEPT:
            counts["correct_accept" if actual == ACCEPT else "false_reject"] += 1
        elif actual == ACCEPT:
            counts["false_accept"] += 1
        else:
            counts["correct_reject"] += 1
            if actual != expected:
                counts["wrong_reject_reason"] += 1
    return dict(counts)


def delay_sweep():
    compute_delays_ms = (0, 1, 25, 50, 75, 99, 100, 101, 150)
    transport_delays_ms = (0, 1, 10, 25, 50, 75, 100, 101)
    rows = []
    for compute_ms in compute_delays_ms:
        for transport_ms in transport_delays_ms:
            total_ms = compute_ms + transport_ms
            packet = Packet(1, 1, 200, 200, 200, 200, 200 + compute_ms)
            for active_revision in (1, 2):
                expected = WRONG_REVISION
                if active_revision == 1:
                    expected = ACCEPT if total_ms <= TTL_MS else EXPIRED
                row = {
                    "compute_ms": compute_ms,
                    "transport_ms": transport_ms,
                    "total_age_ms": total_ms,
                    "active_revision": active_revision,
                    "expected": expected,
                    "actual": decide(POLICIES["required_dynamic_revision_watermark"], packet,
                                     packet.completed_ms + transport_ms, active_revision, 0),
                }
                rows.append(row)
    return {
        "compute_delays_ms": compute_delays_ms,
        "transport_delays_ms": transport_delays_ms,
        "counts_by_active_revision": {
            str(revision): count_decisions(row for row in rows if row["active_revision"] == revision)
            for revision in (1, 2)
        },
        "cases": rows,
    }


def run():
    traces = scenarios()
    runs = {}
    all_counts = {}
    for name, policy in POLICIES.items():
        scenario_runs = {label: run_scenario(events, policy) for label, events in traces.items()}
        runs[name] = scenario_runs
        all_counts[name] = count_decisions(row for rows in scenario_runs.values() for row in rows)

    sweep = delay_sweep()
    expected_errors = {
        "historical_min_revision": (7, 2),
        "historical_min_revision_watermark": (7, 0),
        "required_dynamic_revision": (0, 2),
        "required_dynamic_revision_watermark": (0, 0),
    }
    for name, (false_rejects, false_accepts) in expected_errors.items():
        counts = all_counts[name]
        assert (counts["false_reject"], counts["false_accept"]) == (false_rejects, false_accepts)
    assert all(row["actual"] == row["expected"]
               for rows in runs["required_dynamic_revision_watermark"].values() for row in rows)
    assert all(row["actual"] == row["expected"] for row in sweep["cases"])

    return {
        "description": "Local deterministic discrete-event experiment for DBA V2.2 section 5.1",
        "python_version": platform.python_version(),
        "ttl_ms": TTL_MS,
        "scope": {
            "clock": "Single virtual monotonic clock. Arrival at age exactly equal to TTL is valid.",
            "history": "Transitive history is represented by one inherited observation timestamp. "
                       "The two required dynamic samples are the ones the packet actually used.",
            "version": "All policies require the packet's target revision to match the active revision.",
            "watermark": "Request sequence assigned at issuance. The watermark tracks accepted "
                         "sequences within the active revision and resets on revision change.",
            "oracle": "Named scenario outcomes are assigned in the test data. The delay sweep uses "
                      "the sum of the specified compute and transport delays.",
            "limits": "Synthetic timestamps. No real sensor, model, transport, clock-skew or "
                      "actuator safety behavior is measured.",
        },
        "revision_changes": {
            label: [asdict(event) for event in events if isinstance(event, TargetChange)]
            for label, events in traces.items()
            if any(isinstance(event, TargetChange) for event in events)
        },
        "scenario_summary": all_counts,
        "scenario_details": runs,
        "delay_sweep": sweep,
        "checks_passed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("timing_results.json"))
    args = parser.parse_args()
    results = run()
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "scenario_summary": results["scenario_summary"],
        "delay_sweep_counts": results["delay_sweep"]["counts_by_active_revision"],
        "checks_passed": results["checks_passed"],
    }, indent=2))


if __name__ == "__main__":
    main()
