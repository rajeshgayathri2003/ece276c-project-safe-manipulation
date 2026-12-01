"""Nonlinear MPC over Panda joint velocities, shared by all four methods.

    min   sum_{k=1}^{N-1} w_ee ||p_ee(q_k) - g||^2  +  sum_{k=0}^{N-1} w_u ||u_k||^2
          + w_T ||p_ee(q_N) - g||^2
    s.t.  q_{k+1} = q_k + dt u_k,      q_0 = measured joint positions
          q_lower <= q_k <= q_upper,   |u_k| <= qd_max
          collision constraint built from h_{i,k} (see constraints.py)

The MPC knows nothing about how the obstacle is predicted or which collision
constraint is used: the obstacle prediction (centers and radii for k = 0..N)
is a solve-time parameter, and the constraint object is passed in. The four
methods are just the four (predictor, constraint) combinations.

Solved with IPOPT through CasADi, warm-started from the previous solution
shifted by one step. Only u_0 should be applied before replanning.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import casadi as ca
import numpy as np

from ..robot.bounding_spheres import BoundingSpheres
from ..robot.panda_kinematics import PandaKinematics
from .constraints import CollisionConstraint, clearance


@dataclass
class MPCConfig:
    dt: float = 0.05
    horizon: int = 20
    d_safe: float = 0.03
    w_ee: float = 1.0
    w_u: float = 0.01
    w_terminal: float = 10.0
    q_margin: float = 0.05  # keep this far [rad] inside the URDF joint limits
    max_iter: int = 100
    max_cpu_time: float = 1.0  # solver budget per solve [s]

    @classmethod
    def from_dict(cls, d: dict) -> "MPCConfig":
        w = d.get("weights", {})
        return cls(
            dt=d["dt"], horizon=d["horizon"], d_safe=d["d_safe"],
            w_ee=w.get("ee_position", cls.w_ee), w_u=w.get("joint_velocity", cls.w_u),
            w_terminal=w.get("terminal", cls.w_terminal),
            q_margin=d.get("q_margin", cls.q_margin),
            max_iter=d.get("max_iter", cls.max_iter), max_cpu_time=d.get("max_cpu_time", cls.max_cpu_time),
        )


@dataclass
class MPCSolution:
    u0: np.ndarray            # (7,) command to apply now
    q_traj: np.ndarray        # (N+1, 7) predicted joint positions, q_traj[0] = q0
    u_traj: np.ndarray        # (N, 7) planned joint velocities
    success: bool
    status: str
    solve_time: float         # wall-clock seconds
    iterations: int
    min_predicted_h: float    # min_{i,k>=1} h_{i,k} of the returned plan


class MPC:
    def __init__(self, kin: PandaKinematics, spheres: BoundingSpheres,
                 constraint: CollisionConstraint, cfg: MPCConfig):
        self.kin, self.spheres, self.constraint, self.cfg = kin, spheres, constraint, cfg
        N, dt, nq = cfg.horizon, cfg.dt, 7

        # Decision variables (multiple shooting): q_1..q_N and u_0..u_{N-1}.
        Q = ca.SX.sym("Q", nq, N)
        U = ca.SX.sym("U", nq, N)
        # Parameters: q_0, goal, obstacle centers (k=0..N), obstacle radii (k=0..N).
        q0 = ca.SX.sym("q0", nq)
        goal = ca.SX.sym("goal", 3)
        obs_c = ca.SX.sym("obs_c", 3, N + 1)
        obs_r = ca.SX.sym("obs_r", N + 1)

        Qfull = ca.horzcat(q0, Q)  # q_0..q_N
        cost = 0
        for k in range(1, N + 1):
            e = kin.ee_position(Qfull[:, k]) - goal
            cost += (cfg.w_terminal if k == N else cfg.w_ee) * ca.sumsqr(e)
        cost += cfg.w_u * ca.sumsqr(U)

        dyn = ca.vec(Qfull[:, 1:] - Qfull[:, :-1] - dt * U)  # == 0
        H = ca.horzcat(*[
            clearance(spheres.centers(Qfull[:, k]), spheres.radii, obs_c[:, k], obs_r[k], cfg.d_safe)
            for k in range(N + 1)
        ])
        col = constraint.build(H)  # >= 0

        self._n_dyn, self._n_col = dyn.shape[0], col.shape[0]
        w = ca.vertcat(ca.vec(Q), ca.vec(U))
        p = ca.vertcat(q0, goal, ca.vec(obs_c), obs_r)
        nlp = {"x": w, "p": p, "f": cost, "g": ca.vertcat(dyn, col)}
        opts = {
            "print_time": False,
            "ipopt.print_level": 0,
            "ipopt.sb": "yes",
            "ipopt.max_iter": cfg.max_iter,
            "ipopt.max_cpu_time": cfg.max_cpu_time,
            "ipopt.tol": 1e-6,
            "ipopt.acceptable_tol": 1e-4,
            "ipopt.warm_start_init_point": "yes",
            "ipopt.mu_strategy": "adaptive",
        }
        self._solver = ca.nlpsol("mpc", "ipopt", nlp, opts)
        self._H = ca.Function("H", [w, p], [H])

        qlo = kin.q_lower + cfg.q_margin
        qhi = kin.q_upper - cfg.q_margin
        self._lbx = np.concatenate([np.tile(qlo, N), np.tile(-kin.qd_max, N)])
        self._ubx = np.concatenate([np.tile(qhi, N), np.tile(kin.qd_max, N)])
        self._lbg = np.zeros(self._n_dyn + self._n_col)
        self._ubg = np.concatenate([np.zeros(self._n_dyn), np.full(self._n_col, np.inf)])
        self.reset()

    def reset(self) -> None:
        """Drop the warm start (call at the start of a trial)."""
        self._w0 = None
        self._lam_x0 = None
        self._lam_g0 = None

    def solve(self, q0: np.ndarray, goal: np.ndarray,
              obs_centers: np.ndarray, obs_radii: np.ndarray) -> MPCSolution:
        """Plan from joint positions q0 toward an end-effector goal.

        obs_centers: (N+1, 3), obs_radii: (N+1,) from an ObstaclePredictor.
        """
        N, nq = self.cfg.horizon, 7
        q0 = np.asarray(q0, dtype=float)
        p = np.concatenate([q0, goal, np.asarray(obs_centers, dtype=float).ravel(), obs_radii])

        if self._w0 is None:  # cold start: hold still
            w0 = np.concatenate([np.tile(q0, N), np.zeros(nq * N)])
            args = {}
        else:
            w0 = self._w0
            args = {"lam_x0": self._lam_x0, "lam_g0": self._lam_g0}

        t0 = time.perf_counter()
        sol = self._solver(x0=w0, p=p, lbx=self._lbx, ubx=self._ubx,
                           lbg=self._lbg, ubg=self._ubg, **args)
        solve_time = time.perf_counter() - t0
        stats = self._solver.stats()

        w = np.array(sol["x"]).ravel()
        Q = w[: nq * N].reshape(N, nq)       # column-major vec -> rows are steps
        U = w[nq * N:].reshape(N, nq)
        H = np.array(self._H(w, p))
        success = bool(stats["success"])

        if success:
            # Warm start for the next call: shift by one step, repeat the last.
            Qs = np.vstack([Q[1:], Q[-1:]])
            Us = np.vstack([U[1:], U[-1:]])
            self._w0 = np.concatenate([Qs.ravel(), Us.ravel()])
            self._lam_x0 = np.array(sol["lam_x"]).ravel()
            self._lam_g0 = np.array(sol["lam_g"]).ravel()
        else:
            self.reset()

        return MPCSolution(
            u0=U[0].copy(), q_traj=np.vstack([q0, Q]), u_traj=U, success=success,
            status=stats["return_status"], solve_time=solve_time,
            iterations=int(stats.get("iter_count", -1)), min_predicted_h=float(H[:, 1:].min()),
        )
