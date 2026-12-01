"""Run one method on one scenario for a single (speed, noise, seed).

Example:
    python scripts/run_experiment.py --method configs/methods/mpc.yaml \
        --scenario configs/scenarios/constant_velocity.yaml --speed 0.4 --noise 0.01 --gui

Writes results/<method>/<scenario>_v<speed>_n<noise>_s<seed>.{npz,json}.
--speed/--noise/--seed default to the first value listed in the scenario.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from safe_manipulation.evaluation.metrics import summarize
from safe_manipulation.evaluation.runner import run_trial

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=ROOT / "configs/base.yaml", type=Path)
    ap.add_argument("--method", default=ROOT / "configs/methods/mpc.yaml", type=Path)
    ap.add_argument("--scenario", default=ROOT / "configs/scenarios/constant_velocity.yaml", type=Path)
    ap.add_argument("--speed", type=float)
    ap.add_argument("--noise", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--gui", action="store_true", help="open the PyBullet viewer")
    ap.add_argument("--out", default=ROOT / "results", type=Path)
    args = ap.parse_args()

    base, method, scenario = (yaml.safe_load(open(f)) for f in (args.base, args.method, args.scenario))
    speed = scenario["speeds"][0] if args.speed is None else args.speed
    noise = scenario["noise_std"][0] if args.noise is None else args.noise
    seed = scenario["seeds"][0] if args.seed is None else args.seed

    log = run_trial(base, method, scenario, speed, noise, seed, gui=args.gui)
    arrays = log.arrays()
    summary = summarize(arrays, log.meta)

    out_dir = args.out / method["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{scenario['name']}_v{speed}_n{noise}_s{seed}"
    np.savez_compressed(out_dir / f"{stem}.npz", **arrays)
    (out_dir / f"{stem}.json").write_text(json.dumps(summary, indent=2))

    for k, v in summary.items():
        print(f"{k:>22}: {v:.4f}" if isinstance(v, float) else f"{k:>22}: {v}")
    print(f"\nsaved {out_dir / stem}.npz/.json")


if __name__ == "__main__":
    main()
