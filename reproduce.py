"""Verify the archive or run a group of experiments in a fresh directory."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments" / "dba-v22-local"
VENDOR = ROOT / "vendor" / "dsh-memory-dba"
MODEL_NAME = "RWKV-x070-World-1.5B-v3-20250127-ctx4096.pth"

CPU = ("timing_experiment.py", "control_execution_experiment.py", "control_gradient_experiment.py",
       "cache_experiment.py", "memory_probe.py")
VISION = ("vision_bridge_experiment.py", "vision_resolution_sweep.py", "vision_latent_count_experiment.py",
          "vision_latent_cascade_experiment.py", "vision_location_experiment.py")
STATE = ("grid_experiment.py", "role_split_experiment.py")
CHAIN = "rwkv_chain_ablation.py"
NOTEBOOK = "notebook_role_experiment.py"
LIVE = "live_token_experiment.py"
SPATIAL = "vision_spatial_experiment.py"
NOISE = "grid_noise_experiment.py"
FLIP = "rwkv_hidden_flip_experiment.py"
FEEDBACK = "rwkv_feedback_attribution.py"
AUDIT = "audit_results.py"
RWKV = (*STATE, CHAIN, NOISE, FLIP, FEEDBACK)
NEW_RUNS = {
    SPATIAL: (
        ("vision_spatial_results.json", ()),
        *((f"vision_spatial_ablation_{variant}{suffix}.json",
           ("--counts", str(count), "--ablation", variant))
          for count, suffix, variants in (
              (20, "", ("no_coord", "no_pe", "no_query", "no_cross")),
              (1, "_k1", ("no_coord", "no_pe")),
          )
          for variant in variants),
    ),
    NOISE: (
        ("grid_noise_results.json", ()),
        ("grid_noise_ablation_results.json",
         ("--variants", "baseline,curriculum,curriculum_aux,curriculum_norm,full",
          "--modes", "bidirectional")),
    ),
    FLIP: (
        ("rwkv_hidden_flip_results.json", ("--reveal", "random")),
        ("rwkv_hidden_flip_neverhidden_results.json", ("--reveal", "never")),
    ),
    FEEDBACK: (
        ("rwkv_feedback_attribution_g1_inj0.json", ("--feedback-gain", "1.0")),
        ("rwkv_feedback_attribution_g0.24_inj128.json", ("--inject-change", "128")),
        ("rwkv_feedback_attribution_g0.24_inj128mixed_testmixed.json",
         ("--inject-change", "128", "--inject-mode", "mixed", "--test-mode", "mixed")),
    ),
}
GROUPS = {
    "cpu": CPU, "fixed-slots": (LIVE,), "vision": VISION, "notebook": (NOTEBOOK,),
    "rwkv-state": STATE, "rwkv-chain": (CHAIN,), "rwkv-smoke": (CHAIN,),
    "vision-spatial": (SPATIAL,), "grid-noise": (NOISE,),
    "rwkv-hidden-flip": (FLIP,), "rwkv-feedback": (FEEDBACK,),
    "all": (NOTEBOOK, *STATE, *CPU, LIVE, *VISION, CHAIN, SPATIAL, NOISE, FLIP, FEEDBACK),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_manifest():
    manifest = json.loads((ROOT / "experiment-manifest.json").read_bytes())
    for entry in manifest["entries"]:
        for kind in ("script", "result"):
            path = EXPERIMENTS / entry[kind]
            if digest(path) != entry[kind + "_sha256"]:
                raise ValueError(f"SHA-256 mismatch: {path.name}")
        for record in entry.get("additional_records", []):
            if digest(EXPERIMENTS / record["file"]) != record["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {record['file']}")
    for artifact in manifest["supporting_files"]:
        if digest(EXPERIMENTS / artifact["file"]) != artifact["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {artifact['file']}")
    if digest(EXPERIMENTS / "grid_states.pt") != manifest["state_cache_sha256"]:
        raise ValueError("SHA-256 mismatch: grid_states.pt")
    print(f"Verified {len(manifest['entries'])} experiment families, their records, and support files.", flush=True)
    return [entry[k] for entry in manifest["entries"] for k in ("script", "result")]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("verify", "audit", *GROUPS))
    parser.add_argument("--model", type=Path, default=ROOT / "models" / MODEL_NAME)
    parser.add_argument("--out", type=Path, help="New output directory, default: runs/<UTC time>-<group>")
    args = parser.parse_args()
    files = verify_manifest()
    if args.group == "verify":
        return
    steps = GROUPS.get(args.group, ())
    model = args.model.resolve()
    if any(name in RWKV for name in steps) and not model.is_file():
        parser.error(f"checkpoint not found: {model}. See the download in README.md, then use --model.")
    if NOTEBOOK in steps and not shutil.which("node"):
        parser.error("Node.js 22 or later is required by the Notebook CLI.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = (args.out or ROOT / "runs" / f"{stamp}-{args.group}").resolve()
    output.mkdir(parents=True)
    if args.group == "audit":
        subprocess.run([sys.executable, str(EXPERIMENTS / AUDIT),
                        "--output", str(output / "audit_results.json")], check=True)
        return
    for name in (*files, "rwkv_runtime.py"):
        shutil.copyfile(EXPERIMENTS / name, output / name)
    if "grid_experiment.py" not in steps:
        shutil.copyfile(EXPERIMENTS / "grid_states.pt", output / "grid_states.pt")
    if NOISE in steps:
        shutil.copyfile(EXPERIMENTS / "grid_noise_states.pt", output / "grid_noise_states.pt")

    for name in steps:
        command = [sys.executable, str(output / name)]
        if name in RWKV:
            command += ["--model", str(model)]
        if name == NOTEBOOK:
            command += ["--package-root", str(VENDOR)]
        if args.group == "rwkv-smoke":
            command += ["--quick", "--epochs", "8", "--train-repeat", "1"]
        print(f"Running {name} in {output}", flush=True)
        if name == SPATIAL:
            command += ["--digit-aux-weight", "0.5"]
        if name in NEW_RUNS:
            for result, options in NEW_RUNS[name]:
                subprocess.run([*command, *options, "--output", str(output / result)], cwd=output, check=True)
        else:
            subprocess.run(command, cwd=output, check=True)
    print(f"Completed {len(steps)} experiment families. Results: {output}", flush=True)


if __name__ == "__main__":
    main()

