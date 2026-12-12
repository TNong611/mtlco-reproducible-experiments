
"""Timed MTLCO loop using a two-gate simulator and independent wall-clock workers."""

from argparse import ArgumentParser
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import perf_counter_ns, sleep
import json
import platform
import sys
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
SUITES = REPO / "experiments" / "dba-v22-local"
VENDOR = REPO / "vendor" / "dsh-memory-dba"
sys.path.insert(0, str(SUITES))

import rwkv_chain_ablation as chain
import torch
from planner import encode_request, fit_planner, start_notebook
from vision_frontend import encode_percept, fit_vision, render_frame


NS_PER_MS = 1_000_000
WARMUP_MS = 1500
TRIAL_MS = 3950
PERIODS_MS = {"camera": 50, "dmst": 150, "rwkv": 80, "perception_action": 35, "motor": 10}
PHASE_MS = {"camera": 0, "dmst": 8, "rwkv": 15, "perception_action": 4, "motor": 2}
MAX_REFERENCE_AGE_MS = 250
SEED = 101
CAMERA_SEED = 810_000


class Mailboxes:
    """Publish a complete snapshot in place of a queue of superseded messages."""

    def __init__(self):
        self.lock = Lock()
        self.messages = {}

    def publish(self, name, message):
        with self.lock:
            self.messages[name] = message

    def read(self, *names):
        with self.lock:
            return tuple(self.messages.get(name) for name in names)


def summarize_ms(values):
    if not len(values):
        return {"n": 0}
    x = np.asarray(values, dtype=np.float64)
    median, p95 = np.quantile(x, [0.5, 0.95])
    return {"n": len(x), "median_ms": round(float(median), 3), "p95_ms": round(float(p95), 3),
            "max_ms": round(float(x.max()), 3)}


def latency_ns(delta):
    return delta / NS_PER_MS


def wait_until(deadline, stop):
    while not stop.is_set():
        remaining = deadline - perf_counter_ns()
        if remaining <= 0:
            return True
        sleep(min(remaining / 1e9, 0.05))
    return False


def periodic(period, phase, origin, end, stop, job, clock_rows):
    """Skip expired slots instead of issuing a burst of catch-up commands."""
    deadline = origin + phase * NS_PER_MS
    period_ns = period * NS_PER_MS
    while deadline < end and wait_until(deadline, stop):
        started = perf_counter_ns()
        if started >= end:
            return
        skipped = (started - deadline) // period_ns
        deadline += skipped * period_ns
        active = job()
        done = perf_counter_ns()
        clock_rows.append({"deadline_ns": deadline, "started_ns": started, "done_ns": done,
                           "skipped": int(skipped), "did_work": active})
        deadline += period_ns


def build_schedule(trials, occluded_change):
    """Alternate the preferred gate and test a change that occurs behind the occluder."""
    events = [{"offset_ms": 0, "type": "request", "revision": 0, "request": 1, "rule": "allow-a"}]
    scene = 0
    revision = 0
    for trial in range(trials):
        origin = WARMUP_MS + trial * TRIAL_MS
        target = (trial + 1) % 2
        occluder = 1 << target
        closed = 3 ^ occluder

        revision += 1
        events.append({"offset_ms": origin, "type": "request", "trial": trial,
                       "revision": revision, "request": 1 - target, "rule": ("allow-a", "allow-b")[target],
                       "probe": "rule_to_action", "expected": target, "window_ms": 950})
        # Permit the alternate before perturbing the plant. The requested preference is the same.
        revision += 1
        events.append({"offset_ms": origin + 1000, "type": "request", "trial": trial,
                       "revision": revision, "request": target, "rule": "allow-both"})
        if occluded_change == "close":
            phases = (
                (1600, 3, occluder, None, None),
                (1870, closed, occluder, None, None),
                (2180, closed, 0, "reveal_to_action", 1 - target),
                (3100, 3, 0, "visible_change_to_action", target),
            )
        else:
            phases = (
                (1400, closed, 0, None, None),
                (1720, closed, occluder, None, None),
                (1870, 3, occluder, None, None),
                (2180 + (11 * trial) % 47, 3, 0, "reveal_to_action", target),
                (3100, closed, 0, "visible_change_to_action", 1 - target),
                (3930, 3, 0, None, None),
            )
        for offset, mask, hidden, label, expected in phases:
            scene += 1
            event = {"offset_ms": origin + offset, "type": "scene", "trial": trial,
                     "scene": scene, "mask": mask, "hidden": hidden, "revision": revision}
            if label:
                event.update(probe=label, expected=expected, window_ms=800)
            events.append(event)
    return events


def score(events, applied):
    rows = []
    for event in events:
        if "probe" not in event:
            continue
        start = event["actual_ns"]
        end = start + event["window_ms"] * NS_PER_MS
        first = first_recurrent = None
        for tick in applied:
            if tick["applied_ns"] < start:
                continue
            if tick["applied_ns"] >= end:
                break
            if tick["revision"] != event["revision"] or tick["applied"] != event["expected"]:
                continue
            if event["type"] == "request":
                first = first_recurrent = tick
                break
            if tick["scene"] != event["scene"] or tick["captured_ns"] < start:
                continue
            if first is None:
                first = tick
            if tick["rwkv_scene"] == event["scene"] and tick["rwkv_capture_ns"] >= start:
                first_recurrent = tick
                break

        def reading(tick):
            if tick is None:
                return None
            return {"latency_ms": latency_ns(tick["applied_ns"] - start),
                    "motor_tick": tick["tick"], "reference_id": tick["reference_id"]}

        row = {"trial": event["trial"], "probe": event["probe"], "event_ns": start,
               "window_ms": event["window_ms"], "expected": event["expected"],
               "first_correct": reading(first), "first_correct_with_fresh_rwkv": reading(first_recurrent)}
        if event["probe"] == "reveal_to_action":
            preceding = next((t for t in reversed(applied) if t["applied_ns"] < start), None)
            row["correct_immediately_before_reveal"] = (
                preceding is not None and preceding["applied"] == event["expected"])
        rows.append(row)
    summary = {}
    for kind in ("rule_to_action", "visible_change_to_action", "reveal_to_action"):
        group = [r for r in rows if r["probe"] == kind]
        stats = {"trials": len(group), "window_ms": group[0]["window_ms"] if group else None}
        for name in ("first_correct", "first_correct_with_fresh_rwkv"):
            values = [r[name]["latency_ms"] for r in group if r[name] is not None]
            stats[name] = {**summarize_ms(values), "timeouts": len(group) - len(values)}
        if kind == "reveal_to_action":
            stats["correct_immediately_before_reveal"] = sum(r["correct_immediately_before_reveal"] for r in group)
        summary[kind] = stats
    return rows, summary


def clock_metrics(clocks, start, end):
    result = {}
    for name, full in clocks.items():
        rows = [row for row in full if start <= row["started_ns"] < end]
        times = np.array([row["started_ns"] for row in rows], dtype=np.int64)
        intervals = np.diff(times) / NS_PER_MS
        wall_compute = [latency_ns(r["done_ns"] - r["started_ns"]) for r in rows if r["did_work"]]
        expected = PERIODS_MS[name]
        absolute_jitter = np.abs(intervals - expected)
        result[name] = {
            "period_ms": expected, "ticks": len(rows), "dropped_slots": sum(r["skipped"] for r in rows),
            "interval_ms": summarize_ms(intervals), "absolute_jitter_ms": summarize_ms(absolute_jitter),
            "interval_over_1_5_periods": int((intervals > 1.5 * expected).sum()),
            "active_loop_wall_compute_ms": summarize_ms(wall_compute),
        }
    return result


def run_loop(trials, rwkv, codec, heads, model, planner, notebook, camera_seed, occluded_change):
    bus = Mailboxes()
    stop = Event()
    errors = SimpleQueue()
    clocks = {name: [] for name in PERIODS_MS}
    events = build_schedule(trials, occluded_change)
    trace = {name: [] for name in ("notebook", "dmst", "camera", "rwkv", "reference", "applied")}

    gate_codes = torch.stack((codec.codes["left"], codec.codes["right"])).cpu()
    wheel_code = codec.codes["wheel"][0].cpu()
    body_codes = codec.codes["feedback"].cpu()
    goal_codes = codec.codes["goal"].cpu()
    heads_cpu = deepcopy(heads).cpu().eval()
    motor_weight = heads_cpu.motor_decoder.weight.detach().numpy()
    motor_bias = heads_cpu.motor_decoder.bias.detach().numpy()
    empty_goal_condition = torch.zeros(1, chain.MODEL_WIDTH)
    empty_live_slots = torch.zeros(2, chain.CODE_WIDTH)
    rwkv_state = rwkv.zeros(1)
    planner.reset()
    bus.publish("scene", {"scene": 0, "mask": 3, "hidden": 0})
    bus.publish("feedback", {"latent": body_codes[chain.IDLE:chain.IDLE + 1], "tick": -1})
    last_notebook_revision = last_goal_revision = -1
    last_rwkv_inputs = None
    origin = perf_counter_ns() + 400 * NS_PER_MS
    end = origin + (WARMUP_MS + TRIAL_MS * trials) * NS_PER_MS

    def notebook_worker():
        nonlocal last_notebook_revision
        while not stop.is_set():
            (request,) = bus.read("intent")
            if request is None or request["revision"] == last_notebook_revision:
                stop.wait(0.005)
                continue
            started = perf_counter_ns()
            vector, info = notebook.lookup(request["rule"])
            done = perf_counter_ns()
            record = {"revision": request["revision"], "rule": request["rule"],
                      "started_ns": started, "ready_ns": done, **info}
            trace["notebook"].append(record)
            last_notebook_revision = request["revision"]
            bus.publish("rule", {**record, "latent": vector})

    def camera():
        (scene,) = bus.read("scene")
        captured = perf_counter_ns()
        index = len(trace["camera"])
        frame = render_frame(scene["mask"], scene["hidden"], camera_seed + index)
        latent = encode_percept(model, frame, gate_codes, wheel_code)
        record = {"frame": index, "scene": scene["scene"], "captured_ns": captured,
                  "ready_ns": perf_counter_ns()}
        trace["camera"].append(record)
        bus.publish("camera", {**record, "latent": latent})
        return True

    @torch.inference_mode()
    def dmst():
        request, rule, perception, condition = bus.read("intent", "rule", "perception", "condition")
        if (request is None or rule is None or perception is None or
                request["revision"] == last_goal_revision or rule["revision"] != request["revision"]):
            return False
        started = perf_counter_ns()
        state_slots = condition["live_state"] if condition else empty_live_slots
        goal = planner.plan(perception["latent"][0, :2], state_slots, rule["latent"],
                            request["intent"], goal_codes)
        (latest_request,) = bus.read("intent")
        if latest_request["revision"] != request["revision"]:
            return True
        planner.commit(goal)
        publish_goal(request, rule, perception, condition, goal, started)
        return True

    def publish_goal(request, rule, perception, condition, goal, started):
        nonlocal last_goal_revision
        record = {"revision": request["revision"], "started_ns": started, "fact_id": rule["fact_id"],
                  "rule_ready_ns": rule["ready_ns"], "camera_frame": perception["frame"],
                  "state_condition_id": condition["condition_id"] if condition else None,
                  "goal_diagnostic": int((goal @ goal_codes.T).argmax()), "ready_ns": perf_counter_ns()}
        last_goal_revision = request["revision"]
        trace["dmst"].append(record)
        bus.publish("goal", {**record, "latent": goal})

    @torch.inference_mode()
    def recurrent():
        nonlocal rwkv_state, last_rwkv_inputs
        perception, goal = bus.read("perception", "goal")
        if perception is None or goal is None:
            return False
        signature = perception["frame"], goal["revision"]
        if signature == last_rwkv_inputs:
            return False
        started = perf_counter_ns()
        target = goal["latent"].to(rwkv.device)
        fused = codec.embed(perception["latent"].to(rwkv.device),
                            perception["feedback"]["latent"].to(rwkv.device), target)
        features, rwkv_state = rwkv.forward(fused, rwkv_state)
        normalized = ((features - heads.state_mean) / heads.state_scale).clamp(-8, 8)
        state = heads.state_projection(normalized)
        condition = heads.condition_head(torch.cat((state, target), dim=1)).cpu()
        live_state = state[0, :24].tanh().reshape(2, chain.CODE_WIDTH).cpu()
        record = {"condition_id": len(trace["rwkv"]), "revision": goal["revision"],
                  "frame": perception["frame"], "scene": perception["scene"],
                  "captured_ns": perception["captured_ns"], "feedback_tick": perception["feedback"]["tick"],
                  "started_ns": started, "ready_ns": perf_counter_ns()}
        trace["rwkv"].append(record)
        bus.publish("condition", {**record, "latent": condition, "live_state": live_state})
        last_rwkv_inputs = signature
        return True

    @torch.inference_mode()
    def perceive_and_act():
        camera_message, condition, feedback = bus.read("camera", "condition", "feedback")
        if camera_message is None:
            return False
        context = condition["latent"] if condition else empty_goal_condition
        started = perf_counter_ns()
        percept, reference = heads_cpu.perceive_and_act(camera_message["latent"], feedback["latent"], context)
        bus.publish("perception", {**camera_message, "latent": percept, "feedback": feedback})
        if condition:
            record = {"reference_id": len(trace["reference"]), "revision": condition["revision"],
                      "condition_id": condition["condition_id"], "rwkv_scene": condition["scene"],
                      "rwkv_capture_ns": condition["captured_ns"], "frame": camera_message["frame"],
                      "scene": camera_message["scene"], "captured_ns": camera_message["captured_ns"],
                      "feedback_tick": feedback["tick"], "started_ns": started, "ready_ns": perf_counter_ns()}
            trace["reference"].append(record)
            bus.publish("reference", {**record, "latent": reference.numpy()[0]})
        return True

    def execute():
        reference, scene = bus.read("reference", "scene")
        tick = len(trace["applied"])
        started = perf_counter_ns()
        if reference is None or started - reference["ready_ns"] > MAX_REFERENCE_AGE_MS * NS_PER_MS:
            command = chain.WAIT
            applied_reference = {}
        else:
            command = int((motor_weight @ reference["latent"] + motor_bias).argmax())
            applied_reference = reference
        applied, status = chain.robot_step(command, scene["mask"])
        applied_ns = perf_counter_ns()
        bus.publish("feedback", {"latent": body_codes[status:status + 1], "tick": tick})
        record = {key: applied_reference.get(key) for key in
                  ("reference_id", "revision", "scene", "frame", "captured_ns", "condition_id",
                   "rwkv_scene", "rwkv_capture_ns")}
        trace["applied"].append({**record, "tick": tick, "plant_scene": scene["scene"], "requested": command,
                                 "applied": applied, "feedback": status, "applied_ns": applied_ns})
        return True

    def schedule_events():
        for event in events:
            if not wait_until(origin + event["offset_ms"] * NS_PER_MS, stop):
                return
            event["actual_ns"] = perf_counter_ns()
            if event["type"] == "request":
                bus.publish("intent", {"revision": event["revision"], "rule": event["rule"],
                                       "intent": encode_request(event["request"])})
            else:
                bus.publish("scene", {key: event[key] for key in ("scene", "mask", "hidden")})
        wait_until(end, stop)
        stop.set()

    threads = []

    def launch(name, task):
        def supervise():
            try:
                task()
            except Exception:
                errors.put(f"{name}\n{traceback.format_exc()}")
                stop.set()

        thread = Thread(target=supervise, name=name)
        thread.start()
        threads.append(thread)

    launch("notebook", notebook_worker)
    for name, callback in (("camera", camera), ("dmst", dmst), ("rwkv", recurrent),
                           ("perception_action", perceive_and_act), ("motor", execute)):
        def work(name=name, callback=callback):
            periodic(PERIODS_MS[name], PHASE_MS[name], origin, end, stop, callback, clocks[name])

        launch(name, work)

    try:
        schedule_events()
    finally:
        stop.set()
        for thread in threads:
            thread.join()
    if not errors.empty():
        raise RuntimeError(errors.get())

    probes, latency = score(events, trace["applied"])
    intervals = clock_metrics(clocks, origin + WARMUP_MS * NS_PER_MS, end)
    used_references = [row for row in trace["applied"] if row["reference_id"] is not None]
    timing = {**latency, "schedules": intervals, "notebook_lookup_ms": summarize_ms(
        [latency_ns(r["ready_ns"] - r["started_ns"]) for r in trace["notebook"]])}
    return {
        "clock_origin_ns": origin, "timed_window_ms": TRIAL_MS * trials, "trials": trials,
        "occluded_gate_change": occluded_change,
        "metrics": timing, "probe_rows": probes, "events": events, "clocks": clocks, "trace": trace,
        "flow_audit": {"references_applied": len(used_references), "notebook_revisions_read": len(trace["notebook"]),
                       "dmst_revisions_published": len(trace["dmst"]), "rwkv_updates": len(trace["rwkv"]),
                       "camera_frames": len(trace["camera"]), "motor_ticks": len(trace["applied"]),
                       "rwkv_updates_with_motor_feedback": sum(row["feedback_tick"] >= 0 for row in trace["rwkv"])},
    }


def file_sha256(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Pinned public RWKV-7 1.5B checkpoint")
    parser.add_argument("--trials", type=int, default=12, help="Trials per group in each timed run")
    parser.add_argument("--runs", type=int, default=1, help="Timed runs with the same heads and distinct camera noise")
    parser.add_argument("--head-epochs", type=int, default=12)
    parser.add_argument("--train-repeat", type=int, default=2)
    parser.add_argument("--occluded-change", choices=("close", "reopen"), default="close")
    parser.add_argument("--output", type=Path, required=True, help="New JSON result file")
    args = parser.parse_args()
    if min(args.trials, args.runs, args.head_epochs, args.train_repeat) < 1:
        parser.error("trials, runs, head epochs and train-repeat must be positive")
    if args.output.exists():
        parser.error("Choose a new output file.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("A CUDA GPU with BF16 is required.")

    planner, dmst_fit = fit_planner(SEED)
    vision, vision_fit = fit_vision(SEED)
    print(f"Prepared local planner and vision. {dmst_fit} {vision_fit}", flush=True)
    rwkv = chain.FrozenRWKV(args.model)
    codec = chain.SensorAndGoalCodec(rwkv.engine)
    rwkv_check = rwkv.verify()
    train = chain.make_tracks("train", args.train_repeat, 51421)
    valid = chain.make_tracks("validation", 1, 74391)
    rows = chain.training_rows(train, rwkv, codec, 32, 30511)
    validation = chain.training_rows(valid, rwkv, codec, 32, 81240)
    heads, fit = chain.fit_heads(rows, validation, rwkv, SEED, args.head_epochs)
    del rows, validation
    torch.cuda.empty_cache()

    timed = []
    with TemporaryDirectory(prefix="mtlco-asynchronous-") as tmp:
        notebook = start_notebook(VENDOR, Path(tmp))
        for run in range(args.runs):
            print(f"Timed run {run + 1}/{args.runs}, {args.trials} trials per metric", flush=True)
            result = run_loop(args.trials, rwkv, codec, heads, vision, planner, notebook,
                              CAMERA_SEED + 100_000 * run, args.occluded_change)
            timed.append(result)
            print(json.dumps({**result["flow_audit"], **{
                key: value for key, value in result["metrics"].items()
                if key in ("rule_to_action", "visible_change_to_action", "reveal_to_action")
            }}, ensure_ascii=False, indent=2), flush=True)

    result = {
        "experiment": "MTLCO asynchronous two-gate loop",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "system": {"platform": platform.system(), "torch": torch.__version__, "python": platform.python_version(),
                   "gpu": torch.cuda.get_device_name(0), "wall_clock": "time.perf_counter_ns",
                   "control_heads_device": "cpu for PA and motor; cuda for condition and frozen RWKV"},
        "setup": {"seed": SEED, "camera_seed": CAMERA_SEED, "warmup_ms": WARMUP_MS, "trial_ms": TRIAL_MS,
                  "max_reference_age_ms": MAX_REFERENCE_AGE_MS, "periods_ms": PERIODS_MS,
                  "train_tracks": len(train), "validation_tracks": len(valid), "planner_fit": dmst_fit,
                  "vision_fit": vision_fit, "rwkv_checkpoint": rwkv.engine.identity,
                  "rwkv_forward_check": rwkv_check, "action_heads_fit": fit,
                  "code_sha256": {path.name: file_sha256(path) for path in (
                      Path(__file__), ROOT / "planner.py", ROOT / "vision_frontend.py",
                      SUITES / "rwkv_chain_ablation.py", SUITES / "rwkv_runtime.py",
                      SUITES / "live_token_experiment.py", SUITES / "notebook_role_experiment.py")}},
        "runs": timed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()

