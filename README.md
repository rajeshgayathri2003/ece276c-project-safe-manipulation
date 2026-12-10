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

## Frozen MPC parameters

The evaluated methods use [the shared config](configs/base.yaml) and
[the same MPC implementation](src/safe_manipulation/control/mpc.py).

| Setting | Evaluated value |
| --- | --- |
| Control interval and prediction horizon | 50 ms, 20 steps (1 s) |
| Physics integration | 5 ms, 10 substeps per control interval |
| Robot–obstacle margin and obstacle radius | 3 cm and 8 cm |
| Joint position margin and velocity bounds | 0.05 rad inside the URDF position limits for planned states, URDF velocity limits |
| Running position, velocity effort, and terminal position weights | 1.0, 0.01, 10.0 |
| IPOPT iteration and CPU-time limits | 100 iterations and 1.0 s per solve |
| Task goal tolerance and trial timeout | 2 cm and 15 s |
| CBF decay parameter and Kalman inflation multiplier | `gamma=0.2` in both CBF methods, `beta=1.0` in both Kalman methods |

The measured joint position `q_0` initializes the optimization. The
position bounds apply to `q_1` through `q_N`. The distance constraint starts
at `k=1`, and the CBF uses the transition from `k=0`. After a successful solve, the
controller shifts the state and velocity guesses and reuses IPOPT's
multipliers. It clears the warm start at trial start and after a failed
solve. The 50 ms deadline metric uses measured wall time. The separate
1.0 s CPU-time cap is an optimizer setting.

## Reproduce the four-method evaluation

The primary comparison pairs all four methods on the constant-velocity and
maneuvering-bypass paths at 0.2, 0.4 and 0.6 m/s, measurement noise of 0, 1
and 3 cm, and seeds 0 through 4. The inward turn is a separate 0.4 m/s,
1 cm, seed 0 stress case. Run from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/verify_scenarios.py --out results/witnesses
python scripts/run_sweep.py --out results/primary
python scripts/run_sweep.py --scenario configs/scenarios/maneuvering.yaml \
    --speed 0.4 --noise 0.01 --seed 0 --out results/stress
python scripts/plot_results.py --input results/primary --out results/figures
python scripts/plot_results.py --input results/stress --out results/stress_figures
```

The sweep saves one NPZ trajectory and JSON summary per trial plus a CSV and
manifest with the resolved configs, source commit and runtime. To resume
an interrupted sweep, repeat the command with `--resume` in the same
checkout and environment. Trials can run in separate output directories by
scenario and speed using `--scenario` and `--speed`. Pass the directories
to `plot_results.py --input` together to validate and aggregate the full
set. Time comparisons should use the same CPU assignment for all four
methods within a condition.

The exact-forecast script finds feasible witnesses before benchmarking. The
benchmark controllers receive sampled noisy positions. The controller
builds the nonlinear program directly in CasADi and solves it with IPOPT,
including the discrete-time barrier as a CasADi constraint. CBFKit is a
setup dependency, and its JAX barrier utilities are outside the runtime
path. PyBullet uses a 5 ms physics step. The obstacle is scripted and
geometric queries measure true clearance and contact during each 50 ms
control interval, with contact response disabled.

On a failed solve the runner commands zero joint velocity and continues the
trial. On a successful but late solve it applies the first command and logs
a deadline miss. This is a simulation comparison with measured solve
latency. Predicted barrier feasibility depends on the initial margin,
the forecast and continued feasibility.

### Labeled PyBullet replays

Install the `replay` extra if FFmpeg is unavailable. The replay checks
the saved joint states and minimum clearance by reapplying the original
commands, then exports a four-panel MP4 and a PNG from the closest interval.

```bash
python -m pip install -e '.[replay]'
python scripts/replay_results.py --input results/primary \
    --scenario maneuvering_bypass --speed 0.4 --noise 0.01 --seed 0 \
    --out results/replays/maneuvering_bypass.mp4
```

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
