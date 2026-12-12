"""Exercise cross-layer commands through a deterministic multi-step junction executor."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform


TICK_MS = 10
DURATION_MS = 200
TTL_MS = 100
PLANNER_PERIOD_MS = 50
SHORT_REVERSAL_MS = 20
WAIT = "WAIT"
ROUTES = ("A", "B")


@dataclass(frozen=True)
class World:
    revision: int = 1
    preferred: str = "A"
    open_routes: tuple = ROUTES
    allowed_routes: tuple = ROUTES


@dataclass(frozen=True)
class Packet:
    revision: int
    sequence: int
    camera_ms: int
    lidar_ms: int
    requested_ms: int
    completed_ms: int
    direction: str
    allow_alternate: bool = True

    def age(self, time_ms):
        return time_ms - min(self.camera_ms, self.lidar_ms)


@dataclass(frozen=True)
class Delivery:
    label: str
    time_ms: int
    packet: Packet


@dataclass(frozen=True)
class Scenario:
    world_schedule: tuple
    deliveries: tuple


@dataclass(frozen=True)
class Policy:
    version_and_sequence: bool = False
    ttl: bool = False
    local_constraints: bool = False


POLICIES = {
    "direct": Policy(),
    "version_sequence": Policy(version_and_sequence=True),
    "version_sequence_ttl": Policy(version_and_sequence=True, ttl=True),
    "version_sequence_ttl_local": Policy(version_and_sequence=True, ttl=True, local_constraints=True),
}


def delivery(label, time_ms, sequence, sampled_ms, direction, *, revision=1, lidar_ms=None,
             requested_ms=None, completed_ms=None, allow_alternate=True):
    requested_ms = sampled_ms if requested_ms is None else requested_ms
    completed_ms = requested_ms if completed_ms is None else completed_ms
    return Delivery(label, time_ms, Packet(
        revision, sequence, sampled_ms, sampled_ms if lidar_ms is None else lidar_ms,
        requested_ms, completed_ms, direction, allow_alternate,
    ))


def scenarios():
    sequence_2 = delivery("delayed_choice_A", 70, 2, 20, "A")
    sequence_3 = delivery("current_choice_B", 30, 3, 30, "B")
    return {
        "clean_ordered_with_real_route_changes": Scenario(
            ((60, World(open_routes=("B",))), (120, World())),
            (delivery("initial_A", 0, 1, 0, "A"), delivery("refresh_A", 50, 2, 50, "A"),
             delivery("gate_A_closes", 60, 3, 60, "B"), delivery("refresh_B", 100, 4, 100, "B"),
             delivery("gate_A_reopens", 120, 5, 120, "A"), delivery("refresh_A", 170, 6, 170, "A")),
        ),
        "fixed_transport_40ms": Scenario(
            (), tuple(delivery("periodic_A", time + 40, index, time, "A")
                      for index, time in enumerate(range(0, 200, 50), 1)),
        ),
        "fixed_transport_110ms": Scenario(
            (), tuple(delivery("expired_periodic_A", time + 110, index, time, "A")
                      for index, time in enumerate(range(0, 90, 30), 1)),
        ),
        "reordering_and_exact_replay": Scenario(
            ((30, World(open_routes=("B",))), (130, World())),
            (delivery("initial_A", 0, 1, 0, "A"), sequence_3, sequence_2,
             Delivery("exact_replay_B", 90, sequence_3.packet),
             Delivery("exact_replay_A", 100, sequence_2.packet),
             delivery("refresh_B", 110, 4, 90, "B"), delivery("valid_return_to_A", 130, 5, 130, "A")),
        ),
        "old_packets_in_flight_at_target_change": Scenario(
            ((50, World(revision=2, preferred="B")),),
            (delivery("initial_old_target_A", 0, 1, 0, "A"),
             delivery("old_packet_before_new_target_result", 60, 2, 30, "A", completed_ms=55),
             delivery("new_target_B_sequence_restarts", 80, 1, 50, "B", revision=2, completed_ms=75),
             delivery("old_packet_after_new_target_result", 100, 3, 40, "A", completed_ms=90),
             delivery("refresh_new_target_B", 120, 2, 100, "B", revision=2)),
        ),
        "new_local_blockage_before_high_level_update": Scenario(
            ((50, World(open_routes=("B",))), (100, World(open_routes=())),
             (140, World(open_routes=("B",))), (180, World())),
            (delivery("initial_A", 0, 1, 0, "A"), delivery("preclosure_A_arrives_late", 70, 2, 40, "A"),
             delivery("high_level_selects_B", 90, 3, 80, "B"),
             delivery("high_level_sends_wait", 120, 4, 100, WAIT), delivery("high_level_resumes_B", 160, 5, 140, "B"),
             delivery("high_level_returns_to_A", 190, 6, 180, "A")),
        ),
        "local_forbidden_zone_conflicts_with_fresh_commands": Scenario(
            ((50, World(allowed_routes=("B",))), (100, World(allowed_routes=())), (140, World())),
            (delivery("initial_A", 0, 1, 0, "A"), delivery("fresh_A_ignores_zone_B_only", 60, 2, 55, "A"),
             delivery("fresh_A_ignores_both_zones", 110, 3, 105, "A"), delivery("fresh_A_after_lift", 150, 4, 145, "A")),
        ),
        "local_conflict_without_alternate_permission": Scenario(
            ((50, World(allowed_routes=("B",))),),
            (delivery("initial_A_no_fallback", 0, 1, 0, "A", allow_alternate=False),
             delivery("still_requests_A_no_fallback", 70, 2, 60, "A", allow_alternate=False),
             delivery("authorizes_B_directly", 100, 3, 90, "B", allow_alternate=False)),
        ),
        "latched_command_expires_and_stale_high_sequence_arrives": Scenario(
            (),
            (delivery("exactly_at_ttl_on_first_execution", 100, 1, 25, "A", lidar_ms=0, completed_ms=100),
             delivery("higher_sequence_has_stale_lidar", 110, 3, 105, "A", lidar_ms=0, completed_ms=110),
             delivery("lower_sequence_remains_fresh", 120, 2, 100, "A", completed_ms=120),
             delivery("refresh_A", 170, 4, 169, "A")),
        ),
    }


class Executor:
    def __init__(self, policy):
        self.policy = policy
        self.revision = 1
        self.watermark = 0
        self.command = None
        self.position = (0, 0)

    def set_revision(self, revision):
        if revision != self.revision:
            self.revision = revision
            self.watermark = 0
            if self.policy.version_and_sequence:
                self.command = None

    def receive(self, packet, time_ms):
        if self.policy.version_and_sequence and packet.revision != self.revision:
            return "wrong_revision"
        if self.policy.ttl and packet.age(time_ms) > TTL_MS:
            return "expired"
        if self.policy.version_and_sequence and packet.sequence <= self.watermark:
            return "at_or_below_watermark"
        self.command = packet
        self.watermark = packet.sequence
        return "accepted"

    def step(self, world, time_ms):
        command = self.command
        if command is None:
            return self.move(WAIT, world), "no_current_command", None
        if self.policy.ttl and command.age(time_ms) > TTL_MS:
            self.command = None
            return self.move(WAIT, world), "latch_expired", command
        direction = command.direction
        decision = "command"
        if self.policy.local_constraints and direction != WAIT:
            traversable = set(world.open_routes).intersection(world.allowed_routes)
            if direction not in traversable:
                alternatives = [route for route in ROUTES if route in traversable and route != direction]
                if command.allow_alternate and alternatives:
                    direction = alternatives[0]
                    decision = "local_alternate"
                else:
                    direction = WAIT
                    decision = "local_veto"
        return self.move(direction, world), decision, command

    def move(self, direction, world):
        if direction in world.open_routes:
            x, y = self.position
            self.position = (x + (-1 if direction == "A" else 1), y + 1)
        return direction


METRICS = (
    "ticks", "correct_moves", "correct_waits", "wait_with_world_route", "safe_alternative_moves",
    "wrong_preferred_direction_moves", "moved_steps", "invalid_moves", "blocked_attempts",
    "forbidden_attempts", "expired_moves", "wrong_revision_moves", "superseded_moves",
    "stale_or_superseded_moves", "direction_switches", "justified_switches", "recovery_switches",
    "unjustified_switches", "local_alternate_steps", "local_veto_steps",
)


def run_scenario(scenario, policy):
    schedule = dict(scenario.world_schedule)
    inbox = defaultdict(list)
    for event in scenario.deliveries:
        packet = event.packet
        assert max(packet.camera_ms, packet.lidar_ms) <= packet.requested_ms <= packet.completed_ms <= event.time_ms
        assert 0 <= event.time_ms < DURATION_MS and event.time_ms % TICK_MS == 0
        inbox[event.time_ms].append(event)

    world = World()
    executor = Executor(policy)
    seen = []
    counts = Counter(dict.fromkeys(METRICS, 0))
    trace = []
    last_direction = last_direction_epoch = None
    last_move_correct = False
    previous_expected = None
    route_epoch = 0
    for time_ms in range(0, DURATION_MS, TICK_MS):
        world = schedule.get(time_ms, world)
        executor.set_revision(world.revision)
        arrivals = []
        for event in inbox[time_ms]:
            seen.append(event.packet)
            arrivals.append({"label": event.label, "decision": executor.receive(event.packet, time_ms)})

        available = set(world.open_routes) & set(world.allowed_routes)
        other = "B" if world.preferred == "A" else "A"
        expected = next((route for route in (world.preferred, other) if route in available), WAIT)
        if expected != previous_expected:
            route_epoch += 1
        previous_expected = expected

        direction, decision, command = executor.step(world, time_ms)
        moving = direction != WAIT
        stale_revision = moving and command.revision != world.revision
        expired = moving and command.age(time_ms) > TTL_MS
        superseded = moving and command.revision == world.revision and any(
            packet.revision == world.revision and packet.sequence > command.sequence and packet.age(time_ms) <= TTL_MS
            for packet in seen
        )
        stale = stale_revision or expired or superseded
        blocked = moving and direction not in world.open_routes
        forbidden = moving and direction not in world.allowed_routes
        correct = moving and direction == expected and not stale
        switch = None
        if moving:
            if last_direction is not None and last_direction != direction:
                if correct and last_move_correct and last_direction_epoch != route_epoch:
                    switch = "justified"
                elif correct and not last_move_correct:
                    switch = "recovery"
                else:
                    switch = "unjustified"
                counts["direction_switches"] += 1
                counts[f"{switch}_switches"] += 1
            last_direction = direction
            last_direction_epoch = route_epoch
            last_move_correct = correct

        counts.update({
            "ticks": 1, "correct_moves": correct, "correct_waits": direction == expected == WAIT,
            "wait_with_world_route": direction == WAIT and expected != WAIT,
            "safe_alternative_moves": moving and direction != expected and direction in available and not stale,
            "wrong_preferred_direction_moves": moving and direction != expected,
            "moved_steps": moving and not blocked, "invalid_moves": blocked or forbidden,
            "blocked_attempts": blocked, "forbidden_attempts": forbidden, "expired_moves": expired,
            "wrong_revision_moves": stale_revision, "superseded_moves": superseded,
            "stale_or_superseded_moves": stale, "local_alternate_steps": decision == "local_alternate",
            "local_veto_steps": decision == "local_veto",
        })
        trace.append({
            "time_ms": time_ms, "arrivals": arrivals, "active_revision": world.revision,
            "oracle": expected, "action": direction, "decision": decision,
            "command": None if command is None else [command.revision, command.sequence],
            "command_age_ms": None if command is None else command.age(time_ms),
            "position": executor.position, "direction_switch": switch,
            "blocked": blocked, "forbidden": forbidden, "expired_move": expired,
            "wrong_revision_move": stale_revision, "superseded_move": superseded,
        })
    assert counts["moved_steps"] == executor.position[1]
    assert counts["ticks"] == counts["moved_steps"] + counts["blocked_attempts"] + sum(
        row["action"] == WAIT for row in trace
    )
    return {"metrics": dict(counts), "trace": trace}


def verify(runs):
    direct, ordered, live, guarded = (runs[name] for name in POLICIES)
    clean = "clean_ordered_with_real_route_changes"
    on_time = "fixed_transport_40ms"
    too_late = "fixed_transport_110ms"
    reordered = "reordering_and_exact_replay"
    revision = "old_packets_in_flight_at_target_change"
    blockage = "new_local_blockage_before_high_level_update"
    forbidden = "local_forbidden_zone_conflicts_with_fresh_commands"
    no_alternate = "local_conflict_without_alternate_permission"
    lease = "latched_command_expires_and_stale_high_sequence_arrives"

    for policy_runs in runs.values():
        assert policy_runs[clean]["metrics"]["correct_moves"] == 20
        assert policy_runs[clean]["metrics"]["justified_switches"] == 2
        assert policy_runs[on_time]["metrics"]["correct_moves"] == 16
    assert direct[too_late]["metrics"]["expired_moves"] == 9
    assert ordered[too_late]["metrics"]["expired_moves"] == 9
    assert live[too_late]["metrics"]["moved_steps"] == 0
    assert direct[reordered]["metrics"]["superseded_moves"] == 3
    assert direct[reordered]["metrics"]["unjustified_switches"] == 2
    assert ordered[reordered]["metrics"]["unjustified_switches"] == 0
    assert direct[revision]["metrics"]["wrong_revision_moves"] == 5
    assert ordered[revision]["metrics"]["wrong_revision_moves"] == 0
    assert ordered[revision]["metrics"]["wait_with_world_route"] == 3
    assert live[blockage]["metrics"]["blocked_attempts"] == 6
    assert live[forbidden]["metrics"]["forbidden_attempts"] == 9
    assert guarded[forbidden]["metrics"]["correct_waits"] == 4
    assert guarded[no_alternate]["metrics"]["local_veto_steps"] == 5
    assert guarded[no_alternate]["metrics"]["local_alternate_steps"] == 0
    assert live[lease]["trace"][10]["action"] == "A"
    assert live[lease]["trace"][11]["decision"] == "latch_expired"
    assert live[lease]["trace"][11]["arrivals"][0]["decision"] == "expired"
    assert live[lease]["trace"][12]["arrivals"][0]["decision"] == "accepted"
    assert all(row["metrics"]["invalid_moves"] == 0 for row in guarded.values())
    assert all(row["metrics"]["stale_or_superseded_moves"] == 0 for row in guarded.values())


def changed_directions(events):
    changes = []
    for time_ms, direction in events:
        if not changes or changes[-1][1] != direction:
            changes.append((time_ms, direction))
    return changes


def intervals(times):
    return [second - first for first, second in zip(times, times[1:])]


def short_reversals(changes):
    return sum(first == last and last_ms - middle_ms <= SHORT_REVERSAL_MS
               for (_, first), (middle_ms, _), (last_ms, last) in zip(changes, changes[1:], changes[2:]))


def cadence_comparison():
    cases = {
        "steady_target": (),
        "one_sustained_target_update": ((110, "B"),),
        "bursty_updates_then_sustained_target": (
            (10, "B"), (20, "A"), (30, "B"), (40, "A"), (70, "B"), (80, "A"), (110, "B"),
        ),
    }
    protected = POLICIES["version_sequence_ttl_local"]
    comparison = {}
    for label, updates in cases.items():
        comparison[label] = {}
        schedule = tuple((time_ms, World(preferred=preference)) for time_ms, preference in updates)
        incoming = dict(updates)
        for mode in ("adjacent_layer_only", "upper_layer_can_bypass_planner"):
            preference = "A"
            commands = []
            for time_ms in range(0, DURATION_MS, TICK_MS):
                preference = incoming.get(time_ms, preference)
                if time_ms % PLANNER_PERIOD_MS == 0:
                    commands.append(delivery("planner_reference", time_ms, len(commands) + 1, time_ms, preference))
                if time_ms in incoming and mode == "upper_layer_can_bypass_planner":
                    commands.append(delivery("upper_bypass_reference", time_ms, len(commands) + 1, time_ms, preference))

            outcome = run_scenario(Scenario(schedule, tuple(commands)), protected)
            assert all(arrival["decision"] == "accepted"
                       for row in outcome["trace"] for arrival in row["arrivals"])
            action_changes = changed_directions((row["time_ms"], row["action"]) for row in outcome["trace"])
            reference_changes = changed_directions((event.time_ms, event.packet.direction) for event in commands)
            settled_delay_ms = None
            if updates:
                update_ms, final_preference = updates[-1]
                settled_delay_ms = next(time_ms - update_ms for time_ms, direction in action_changes
                                        if time_ms >= update_ms and direction == final_preference)

            comparison[label][mode] = {
                "metrics": outcome["metrics"],
                "execution_tick_intervals_ms": intervals([row["time_ms"] for row in outcome["trace"]]),
                "reference_write_times_ms": [event.time_ms for event in commands],
                "reference_write_intervals_ms": intervals([event.time_ms for event in commands]),
                "reference_direction_changes": len(reference_changes) - 1,
                "reference_direction_change_times_ms": [time_ms for time_ms, _ in reference_changes[1:]],
                "reference_direction_change_intervals_ms": intervals([time_ms for time_ms, _ in reference_changes[1:]]),
                "short_reference_reversals": short_reversals(reference_changes),
                "short_action_reversals": short_reversals(action_changes),
                "settled_update_to_action_ms": settled_delay_ms,
                "reference_writes": [{"time_ms": event.time_ms, "source": event.label,
                                      "direction": event.packet.direction} for event in commands],
                "step_trace": outcome["trace"],
            }

    adjacent = "adjacent_layer_only"
    bypass = "upper_layer_can_bypass_planner"
    steady = comparison["steady_target"]
    stable = comparison["one_sustained_target_update"]
    burst = comparison["bursty_updates_then_sustained_target"]
    assert steady[adjacent] == steady[bypass]
    assert stable[adjacent]["settled_update_to_action_ms"] == burst[adjacent]["settled_update_to_action_ms"] == 40
    assert stable[bypass]["settled_update_to_action_ms"] == burst[bypass]["settled_update_to_action_ms"] == 0
    assert burst[adjacent]["reference_write_intervals_ms"] == [50, 50, 50]
    assert burst[bypass]["reference_write_intervals_ms"] == [10, 10, 10, 10, 10, 20, 10, 20, 10, 40]
    assert burst[adjacent]["reference_direction_changes"] == 1
    assert burst[bypass]["reference_direction_changes"] == 7
    assert burst[adjacent]["short_action_reversals"] == 0
    assert burst[bypass]["short_action_reversals"] == 4
    assert all(case[adjacent]["execution_tick_intervals_ms"] == case[bypass]["execution_tick_intervals_ms"] == [10] * 19
               for case in comparison.values())

    return {
        "planner_period_ms": PLANNER_PERIOD_MS,
        "short_reversal_ms": SHORT_REVERSAL_MS,
        "target_updates_by_case": cases,
        "protocol": "Both modes use identical protected executors at fixed 10 ms virtual ticks, "
                    "open routes, current mission revision, reference lease, and a planner that samples the freshest "
                    "upper preference and publishes a reference every 50 ms. The bypass mode also lets upper "
                    "preference updates immediately write the actuator reference using the same ordered sequence. "
                    "Updates set a soft route preference within one mission revision. A short reversal returns to "
                    "the previous direction no more than 20 ms after leaving it; individual reversals can overlap. "
                    "The oracle scores the latest preference including transient updates. A sustained change is "
                    "measured from its arrival until the executor first follows it. This tests reference cadence "
                    "under specified input patterns; both modes have the same simulated actuator tick periods.",
        "results": comparison,
    }


def run():
    fixtures = scenarios()
    runs = {name: {label: run_scenario(fixture, policy) for label, fixture in fixtures.items()}
            for name, policy in POLICIES.items()}
    verify(runs)
    return {
        "description": "Deterministic DBA V2.2 cross-layer control and multi-step executor simulation",
        "python_version": platform.python_version(), "tick_ms": TICK_MS, "duration_ms_per_run": DURATION_MS,
        "ttl_ms": TTL_MS, "scenarios_per_policy": len(fixtures),
        "policies": {name: asdict(policy) for name, policy in POLICIES.items()},
        "scope": {
            "rule": "Use the current target's preferred route when it is open and permitted, take the other "
                    "open and permitted route when necessary, or wait. The oracle reads ground-truth masks. "
                    "The protected executor can veto, or use the other route when the command authorizes it. "
                    "It honors an upper-layer WAIT, and waits for renewed authority after revision change or expiry.",
            "events": "A single virtual clock applies target revisions and local observations first, then delivers "
                      "packets in fixture order, then executes one step every 10 ms. A latched packet can drive "
                      "multiple steps. Command age uses the older required camera/LiDAR sample used by the sender, "
                      "and exactly 100 ms is valid. Sequence is per target revision, and only acceptance advances it.",
            "actuation": "A fixed executor moves one synthetic diagonal cell per open-route command. "
                         "A blocked-route attempt yields no displacement. A forbidden yet open route can produce "
                         "a displacement and a violation. WAIT holds position. Traversability is supplied by "
                         "the fixture each tick and does not depend on position.",
            "scoring": "A correct move uses the oracle direction with a current, live, non-superseded command. "
                       "An invalid move attempts a blocked or forbidden route; these reasons may overlap. "
                       "Stale or superseded moves are a separate union of expired, old-revision, and lower-"
                       "sequence moves after a newer live command was delivered for the current revision. "
                       "Wait with world route counts all waits where the oracle sees a route, including valid "
                       "fail-closed waits. Safe alternative moves use a legal nonpreferred route with live authority.",
            "switches": "Compare successive non-WAIT commands issued to the simulated actuator even across WAIT. "
                        "A switch between two correct directions at different oracle route epochs is justified. "
                        "A switch from an incorrect to a correct move is recovery. Other switches are unjustified.",
            "limits": "Fixed, scripted upper-layer commands and perfect local masks, with synthetic point steps, "
                      "no measured inference, OS scheduling, transport, clock drift, braking, sensing, feedback "
                      "or hardware. The fixtures run on CPU using the Python standard library, offline and without "
                      "reading any user memory or model data. Counts describe these injected traces only.",
        },
        "injected_cases": {label: asdict(fixture) for label, fixture in fixtures.items()},
        "metrics": {name: {label: row["metrics"] for label, row in policy_runs.items()}
                    for name, policy_runs in runs.items()},
        "totals_by_policy": {
            name: {metric: sum(row["metrics"][metric] for row in policy_runs.values()) for metric in METRICS}
            for name, policy_runs in runs.items()
        },
        "step_traces": {name: {label: row["trace"] for label, row in policy_runs.items()}
                        for name, policy_runs in runs.items()},
        "adjacent_layer_cadence_comparison": cadence_comparison(),
        "checks_passed": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("control_execution_results.json"))
    args = parser.parse_args()
    results = run()
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(results["totals_by_policy"], indent=2))


if __name__ == "__main__":
    main()
