"""Run one trial: method + scenario + (speed, noise, seed) -> logged trajectory.

All methods share goal sequences, obstacle trajectories, noise seeds, bounds,
and solver budgets. Each control step:

    measure obstacle (noisy) -> predictor.update -> predictor.predict
    -> mpc.solve -> apply u_0 (or zero velocity if the solve failed)
    -> simulate one control interval, tracking the true clearance

Solver failures and missed deadlines (solve time > dt) are logged. The
zero-velocity fallback keeps the trial running but is not counted as safe.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..methods import build_controller
from ..sim.obstacle_trajectories import NoisyObserver, make_trajectory
from ..sim.panda_env import PandaEnv


@dataclass
class TrialLog:
    meta: dict
    t: list = field(default_factory=list)
    q: list = field(default_factory=list)
    u: list = field(default_factory=list)
    ee: list = field(default_factory=list)
    goal_index: list = field(default_factory=list)
    obstacle_true: list = field(default_factory=list)
    obstacle_meas: list = field(default_factory=list)
    clearance: list = field(default_factory=list)       # min true clearance over the interval
    solve_time: list = field(default_factory=list)
    solve_success: list = field(default_factory=list)
    solve_status: list = field(default_factory=list)
    min_predicted_h: list = field(default_factory=list)
    goal_reached_times: list = field(default_factory=list)

    def arrays(self) -> dict:
        out = {k: np.asarray(v) for k, v in self.__dict__.items() if k != "meta"}
        out["solve_status"] = np.asarray(self.solve_status, dtype=str)
        return out


def run_trial(base_cfg: dict, method_cfg: dict, scenario_cfg: dict, speed: float,
              noise_std: float, seed: int, gui: bool = False, controller=None) -> TrialLog:
    """Run one trial. Pass `controller=(predictor, mpc)` to reuse a built controller."""
    ctrl, task, sim = base_cfg["control"], base_cfg["task"], base_cfg["sim"]
    dt = ctrl["dt"]
    predictor, mpc = controller if controller is not None else build_controller(base_cfg, method_cfg)
    predictor.reset()
    mpc.reset()

    traj = make_trajectory(scenario_cfg["trajectory"], speed)
    observer = NoisyObserver(noise_std, seed)
    goals = np.asarray(task["goals"], dtype=float)
    env = PandaEnv(base_cfg["obstacle"]["radius"], dt, sim["physics_dt"], gui=gui)
    env.reset(np.asarray(task["q_init"], dtype=float), traj.position(0.0))

    log = TrialLog(meta=dict(method=method_cfg["name"], scenario=scenario_cfg["name"],
                             speed=speed, noise_std=noise_std, seed=seed, dt=dt,
                             n_goals=len(goals), goal_tolerance=task["goal_tolerance"]))
    gi, t = 0, 0.0
    try:
        if gui:
            env.show_goal(goals[gi])
        while t < task["max_time"] - 1e-9 and gi < len(goals):
            q, _ = env.joint_state()
            o_true = traj.position(t)
            z = observer.measure(o_true)
            predictor.update(z, t)
            centers, radii = predictor.predict(ctrl["horizon"], dt)
            sol = mpc.solve(q, goals[gi], centers, radii)
            u = sol.u0 if sol.success else np.zeros(7)

            min_clear = env.step(u, traj, t)
            t += dt
            ee = env.ee_position()

            log.t.append(t); log.q.append(q); log.u.append(u); log.ee.append(ee)
            log.goal_index.append(gi); log.obstacle_true.append(o_true); log.obstacle_meas.append(z)
            log.clearance.append(min_clear); log.solve_time.append(sol.solve_time)
            log.solve_success.append(sol.success); log.solve_status.append(sol.status)
            log.min_predicted_h.append(sol.min_predicted_h)

            if np.linalg.norm(ee - goals[gi]) < task["goal_tolerance"]:
                log.goal_reached_times.append(t)
                gi += 1
                if gui and gi < len(goals):
                    env.show_goal(goals[gi])
    finally:
        env.close()
    return log
