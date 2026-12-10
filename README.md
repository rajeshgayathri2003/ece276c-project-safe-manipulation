# ece276c-project-safe-manipulation
ECE276C UCSD Fall 2026

Safe whole-body collision avoidance for a 7-DoF Franka Panda around a moving
obstacle, using MPC with Kalman obstacle prediction and discrete-time CBF
constraints. See [docs/Project_Proposal.pdf](docs/Project_Proposal.pdf).

## Layout

```
src/safe_manipulation/
  robot/        Panda FK + joint limits (from PyBullet's URDF), bounding spheres
  estimation/   static and constant-velocity Kalman obstacle predictors
  control/      shared MPC (CasADi + IPOPT), distance and discrete-time CBF constraints
  sim/          PyBullet Panda environment, scripted obstacle paths, measurement noise
  evaluation/   trial runner and metrics
  methods.py    builds (predictor, MPC) from a method config
configs/
  base.yaml     dt, horizon, d_safe, cost weights, physics step
  methods/      the four methods (predictor x constraint)
  scenarios/    obstacle paths, speeds, noise levels, seeds
scripts/        run_experiment, run_sweep, check_sphere_coverage, plot_results
tests/          unit tests
notebooks/      exploration and figures
results/        experiment outputs (git-ignored)
docs/           proposal and report
```

## Methods

The four methods share one MPC and differ only in two settings:

| Method              | `predictor` | `constraint` |
|---------------------|-------------|--------------|
| `mpc` (baseline)    | static      | distance     |
| `mpc_kalman`        | kalman      | distance     |
| `mpc_cbf`           | static      | dcbf         |
| `mpc_kalman_cbf`    | kalman      | dcbf         |

## How the methods fit together

```
noisy obstacle measurement
        │
        ▼
  ObstaclePredictor ──► centers o_k, radii r_k  (k = 0..N)
                                   │
                                   ▼
  MPC (shared): cost, q_{k+1} = q_k + dt·u_k, joint/velocity bounds,
       h_ik = ||p_i(q_k) − o_k|| − r_i − r_k − d_safe   ──► CollisionConstraint.build(H) ≥ 0
                                   │
                                   ▼
                         u_0 ─► PyBullet
```

The methods share the same [MPC](src/safe_manipulation/control/mpc.py). The
[discrete-time CBF](src/safe_manipulation/control/constraints.py) applies
`h[k+1] >= (1 - gamma) * h[k]` to each sphere, starting at the measured state
(`k=0`). The condition preserves nonnegative predicted clearance when the
initial clearance is nonnegative and the MPC plan is feasible. Set `gamma`
in the method config to a value in `(0, 1]`.

The [Kalman predictor](src/safe_manipulation/estimation/kalman.py) estimates
position and velocity from position measurements. It propagates the position
covariance across the horizon and increases each obstacle radius by
`beta * sqrt(largest eigenvalue of position covariance)`. Both Kalman methods
use the same filter settings. The assumed measurement standard deviation is
1 cm across the experimental noise levels, the acceleration noise density is
0.16 m²/s³, and the initial velocity standard deviation is 0.5 m/s.

## Running

Use [`maneuvering_bypass.yaml`](configs/scenarios/maneuvering_bypass.yaml) to
compare avoidance on a path that turns away from the base. The bypass was
verified in PyBullet at 0.4 m/s with an exact obstacle forecast.
[`maneuvering.yaml`](configs/scenarios/maneuvering.yaml) turns toward the base
and serves as the infeasible-path stress test at that speed.

```bash
python scripts/run_experiment.py                         # baseline MPC, constant-velocity crossing
python scripts/run_experiment.py --method configs/methods/mpc_cbf.yaml
python scripts/run_experiment.py --gui --speed 0.4 --noise 0.01 \
    --scenario configs/scenarios/maneuvering_bypass.yaml # watch it in the PyBullet viewer
python -m pytest                                         # FK vs PyBullet, sphere coverage, MPC
python scripts/check_sphere_coverage.py                  # sphere coverage report (--fit to refit)
```

Each run writes `results/<method>/<scenario>_v<speed>_n<noise>_s<seed>.{npz,json}`.

## Setup

Requires Python 3.10–3.12 (CBFKit does not support 3.13+). We use 3.11.

```bash
conda env create -f environment.yml   # Python 3.11 + requirements.txt + this package (editable)
conda activate safe-manip
```

After `requirements.txt` changes: `conda env update -f environment.yml --prune`.

Manual equivalent:

```bash
conda create -n safe-manip python=3.11 -y && conda activate safe-manip
pip install -r requirements.txt   # CBFKit (pinned commit), PyBullet, CasADi/IPOPT, JAX, ...
pip install -e .                  # makes `import safe_manipulation` work from scripts/ and tests/
```

No conda? `python3.11 -m venv .venv && source .venv/bin/activate` works too.

Quick check that everything is installed:

```bash
python -c "import cbfkit, jax, casadi, pybullet, pybullet_data, safe_manipulation; print('ok')"
```

The Panda URDF comes with PyBullet: `pybullet_data.getDataPath()` + `franka_panda/panda.urdf`.
