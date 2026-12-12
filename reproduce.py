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
GROUPS = {
    "cpu": CPU, "fixed-slots": (LIVE,), "vision": VISION, "notebook": (NOTEBOOK,),
    "rwkv-state": STATE, "rwkv-chain": (CHAIN,), "rwkv-smoke": (CHAIN,),
    "all": (NOTEBOOK, *STATE, *CPU, LIVE, *VISION, CHAIN),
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
    if digest(EXPERIMENTS / "grid_states.pt") != manifest["state_cache_sha256"]:
        raise ValueError("SHA-256 mismatch: grid_states.pt")
    print(f"Verified {len(manifest['entries'])} scripts, their records, and the synthetic state cache.", flush=True)
    return [entry[k] for entry in manifest["entries"] for k in ("script", "result")]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("verify", *GROUPS))
    parser.add_argument("--model", type=Path, default=ROOT / "models" / MODEL_NAME)
    parser.add_argument("--out", type=Path, help="New output directory, default: runs/<UTC time>-<group>")
    args = parser.parse_args()
    files = verify_manifest()
    if args.group == "verify":
        return
    steps = GROUPS[args.group]
    model = args.model.resolve()
    if any(name in (*STATE, CHAIN) for name in steps) and not model.is_file():
        parser.error(f"checkpoint not found: {model}. See the download in README.md, then use --model.")
    if NOTEBOOK in steps and not shutil.which("node"):
        parser.error("Node.js 22 or later is required by the Notebook CLI.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = (args.out or ROOT / "runs" / f"{stamp}-{args.group}").resolve()
    output.mkdir(parents=True)
    for name in (*files, "rwkv_runtime.py"):
        shutil.copyfile(EXPERIMENTS / name, output / name)
    if "grid_experiment.py" not in steps:
        shutil.copyfile(EXPERIMENTS / "grid_states.pt", output / "grid_states.pt")

    for name in steps:
        command = [sys.executable, str(output / name)]
        if name in (*STATE, CHAIN):
            command += ["--model", str(model)]
        if name == NOTEBOOK:
            command += ["--package-root", str(VENDOR)]
        if args.group == "rwkv-smoke":
            command += ["--quick", "--epochs", "8", "--train-repeat", "1"]
        print(f"Running {name} in {output}", flush=True)
        subprocess.run(command, cwd=output, check=True)
    print(f"Completed {len(steps)} experiments. Results: {output}", flush=True)


if __name__ == "__main__":
    main()

