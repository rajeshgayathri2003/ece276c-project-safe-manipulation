"""Run matched trials serially and save config, telemetry, and a summary CSV."""

import argparse
import csv
from importlib.metadata import version
from itertools import product
import json
import os
from pathlib import Path
import platform
import subprocess

import yaml

from safe_manipulation.evaluation.artifacts import load_summary, save_trial, trial_path, write_json
from safe_manipulation.evaluation.runner import run_trial
from safe_manipulation.methods import build_controller

ROOT = Path(__file__).resolve().parents[1]
PRIMARY = ("constant_velocity", "maneuvering_bypass")
METHODS = ("mpc", "mpc_kalman", "mpc_cbf", "mpc_kalman_cbf")
COMMAND_POLICY = "Apply first command on solver success, even if late. Apply zero velocity on failure."


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def git_output(*args) -> str | None:
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "configs/base.yaml")
    parser.add_argument("--scenario", type=Path, action="append")
    parser.add_argument("--speed", type=float, action="append")
    parser.add_argument("--noise", type=float, action="append")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    base = load_config(args.base)
    scenario_paths = args.scenario or [ROOT / f"configs/scenarios/{name}.yaml" for name in PRIMARY]
    scenarios = [load_config(path) for path in scenario_paths]
    methods = [load_config(ROOT / f"configs/methods/{name}.yaml") for name in METHODS]
    plan = [
        (scenario, speed, noise, seed, method)
        for scenario in scenarios
        for speed, noise, seed, method in product(
            args.speed or scenario["speeds"], args.noise or scenario["noise_std"],
            args.seed or scenario["seeds"], methods,
        )
    ]
    keys = [
        trial_path(args.out, method["name"], scenario["name"], speed, noise, seed)
        for scenario, speed, noise, seed, method in plan
    ]
    if len(set(keys)) != len(keys):
        parser.error("duplicate trial selections")

    runtime = {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {name: version(name) for name in ("numpy", "casadi", "pybullet", "pyyaml")},
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "thread_settings": {
            key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")
        },
    }
    manifest = {
        "git_sha": git_output("rev-parse", "HEAD"),
        "git_status": git_output("status", "--porcelain"),
        "runtime": runtime, "command_policy": COMMAND_POLICY,
        "base": base, "methods": methods, "scenarios": scenarios,
        "overrides": {"speed": args.speed, "noise": args.noise, "seed": args.seed},
        "trial_count": len(plan),
    }
    manifest_path = args.out / "manifest.json"
    args.out.mkdir(parents=True, exist_ok=True)
    if args.resume:
        if not manifest_path.is_file() or json.loads(manifest_path.read_text()) != manifest:
            parser.error("resume requires the original code, environment, and trial plan")
    else:
        if any(args.out.iterdir()):
            parser.error("output directory must be empty for a new sweep")
        write_json(manifest_path, manifest)

    controllers = {}
    rows = []
    for i, ((scenario, speed, noise, seed, method), path) in enumerate(zip(plan, keys), 1):
        name = method["name"]
        metadata = {"command_policy": COMMAND_POLICY, "git_sha": manifest["git_sha"]}
        if args.resume and path.with_name(path.name + ".json").exists():
            summary = load_summary(path)
            expected = {
                **metadata, "method": name, "scenario": scenario["name"],
                "speed": speed, "noise_std": noise, "seed": seed,
            }
            if any(summary.get(key) != value for key, value in expected.items()):
                raise ValueError(f"Existing trial metadata differs for {path}")
        else:
            if name not in controllers:
                controllers[name] = build_controller(base, method)
            trial = run_trial(base, method, scenario, speed, noise, seed, controller=controllers[name])
            summary = save_trial(path, trial.arrays(), {**trial.meta, **metadata})
        rows.append(summary)
        print(
            f'{i:>3}/{len(plan)} {name:<15} {path.name} '
            f'contact={summary["collision_steps"]} min={100 * summary["min_clearance"]:+.2f} cm '
            f'goals={summary["goals_reached"]}/{summary["n_goals"]}',
            flush=True,
        )
    with (args.out / "trials.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
