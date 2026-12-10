"""Find collision-free PyBullet witnesses using exact scripted obstacle forecasts."""

import argparse
from pathlib import Path

import numpy as np

from run_sweep import PRIMARY, ROOT, git_output, load_config
from safe_manipulation.evaluation.artifacts import save_trial, trial_path, write_json
from safe_manipulation.evaluation.metrics import summarize
from safe_manipulation.evaluation.runner import run_trial
from safe_manipulation.methods import build_controller
from safe_manipulation.sim.obstacle_trajectories import make_trajectory
from safe_manipulation.sim.panda_env import PandaEnv


class ExactForecast:
    """Feasibility diagnostic with access to the scripted future."""

    def __init__(self, trajectory, radius):
        self.trajectory = trajectory
        self.radius = radius

    def reset(self):
        self.t = 0.0

    def update(self, measurement, t):
        self.t = t

    def predict(self, horizon, dt):
        centers = [self.trajectory.position(self.t + k * dt) for k in range(horizon + 1)]
        return np.stack(centers), np.full(horizon + 1, self.radius)


def verify_replay(base, controller, trajectory, arrays):
    cfg, kin = controller.cfg, controller.kin
    radius = base["obstacle"]["radius"]
    env = PandaEnv(radius, cfg.dt, base["sim"]["physics_dt"])
    closest = env.true_clearance
    observed_q = []

    def record_clearance():
        observed_q.append(env.joint_state()[0])
        return closest()

    env.true_clearance = record_clearance
    try:
        env.reset(np.asarray(base["task"]["q_init"]), trajectory.position(0.0))
        start_clearance = env.true_clearance()
        for t_end, q, u, gap in zip(arrays["t"], arrays["q"], arrays["u"], arrays["clearance"]):
            np.testing.assert_allclose(env.joint_state()[0], q, atol=1e-10, rtol=0)
            np.testing.assert_allclose(env.step(u, trajectory, t_end - cfg.dt), gap, atol=1e-10, rtol=0)
    finally:
        env.close()
    q = np.stack(observed_q)
    return {
        "initial_clearance": start_clearance,
        "min_joint_limit_margin_rad": float(min(np.min(q - kin.q_lower), np.min(kin.q_upper - q))),
        "max_command_velocity_fraction": float(np.max(np.abs(arrays["u"]) / kin.qd_max)),
        "verified_physics_substeps": len(q) - 1,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, action="append")
    parser.add_argument("--speed", type=float, action="append")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("witness output directory must be empty")
    base = load_config(ROOT / "configs/base.yaml")
    method = load_config(ROOT / "configs/methods/mpc.yaml")
    _, controller = build_controller(base, method)
    scenario_paths = args.scenario or [ROOT / f"configs/scenarios/{name}.yaml" for name in PRIMARY]
    scenarios = [load_config(path) for path in scenario_paths]
    source = {"git_sha": git_output("rev-parse", "HEAD"), "git_status": git_output("status", "--porcelain")}
    radius = base["obstacle"]["radius"]
    witnesses = []
    for scenario in scenarios:
        for speed in args.speed or scenario["speeds"]:
            traj = make_trajectory(scenario["trajectory"], speed)
            predictor = ExactForecast(traj, radius)
            trial = run_trial(base, method, scenario, speed, 0.0, 0, controller=(predictor, controller))
            arrays = trial.arrays()
            metadata = {**trial.meta, **source, "method": "exact_forecast", "forecast": "scripted future",
                        **verify_replay(base, controller, traj, arrays)}
            summary = summarize(arrays, metadata)
            passed = (
                summary["goals_reached"] == summary["n_goals"]
                and min(summary["min_clearance"], summary["initial_clearance"]) > 0
                and summary["min_joint_limit_margin_rad"] >= controller.cfg.q_margin - 1e-7
                and summary["max_command_velocity_fraction"] <= 1 + 1e-7
            )
            metadata["witness_found"] = passed
            path = trial_path(args.out, metadata["method"], scenario["name"], speed, 0.0, 0)
            witnesses.append(save_trial(path, arrays, metadata))
            print(
                f'{scenario["name"]} at {speed} m/s: witness={passed}, '
                f'min clearance={100 * summary["min_clearance"]:+.2f} cm, '
                f'goals={summary["goals_reached"]}/{summary["n_goals"]}',
                flush=True,
            )
    write_json(args.out / "witnesses.json", {
        **source, "base": base, "scenarios": scenarios, "speed_override": args.speed, "trials": witnesses,
    })
    if not all(result["witness_found"] for result in witnesses):
        raise SystemExit("An exact-forecast replay did not find a witness for every selected path.")


if __name__ == "__main__":
    main()
