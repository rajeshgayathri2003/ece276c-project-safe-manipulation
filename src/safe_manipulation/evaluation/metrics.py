"""Per-trial metrics, computed from PyBullet collision geometry and the true
obstacle trajectory (never from the controller's noisy measurements).

- collision: any true clearance <= 0 during the trial
- min_clearance: minimum true robot-obstacle clearance [m]
- goals_reached / goal completion, completion_time [s]
- solver time statistics, solver failure rate, deadline miss rate
  (solve time > control dt). Steps run on the zero-velocity fallback are
  failures, not safe steps.
"""

from __future__ import annotations

import numpy as np


def summarize(arrays: dict, meta: dict) -> dict:
    clearance = np.asarray(arrays["clearance"])
    solve_time = np.asarray(arrays["solve_time"])
    success = np.asarray(arrays["solve_success"], dtype=bool)
    reached = len(arrays["goal_reached_times"])
    return {
        **meta,
        "collision": bool((clearance <= 0).any()),
        "collision_steps": int((clearance <= 0).sum()),
        "min_clearance": float(clearance.min()),
        "goals_reached": reached,
        "goal_completion": reached / meta["n_goals"],
        "completion_time": float(arrays["goal_reached_times"][-1]) if reached == meta["n_goals"] else None,
        "duration": float(arrays["t"][-1]),
        "steps": int(len(clearance)),
        "solve_time_mean_ms": float(1e3 * solve_time.mean()),
        "solve_time_p95_ms": float(1e3 * np.percentile(solve_time, 95)),
        "solve_time_max_ms": float(1e3 * solve_time.max()),
        "solver_failure_rate": float((~success).mean()),
        "deadline_miss_rate": float((solve_time > meta["dt"]).mean()),
    }
