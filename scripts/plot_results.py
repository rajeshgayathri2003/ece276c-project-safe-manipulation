"""Verify matched saved trials and export comparison tables and figures."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_sweep import METHODS
from safe_manipulation.evaluation.artifacts import trial_path
from safe_manipulation.evaluation.metrics import summarize

LABELS = ("MPC", "MPC + Kalman", "MPC + CBF", "MPC + Kalman + CBF")
COLORS = ("#44546A", "#007F86", "#CE6F27", "#6647A7")
SCENARIO_LABELS = {
    "constant_velocity": "Constant velocity", "maneuvering_bypass": "Maneuvering bypass",
    "maneuvering": "Inward-turn stress test",
}


def read_matched(inputs):
    conditions = {}
    all_shas = set()
    shared_setup = None
    scenario_configs = {}
    for directory in inputs:
        manifest = json.loads((directory / "manifest.json").read_text())
        all_shas.add(manifest["git_sha"])
        setup = [manifest[key] for key in ("base", "methods", "command_policy")]
        if shared_setup is None:
            shared_setup = setup
        elif setup != shared_setup:
            raise ValueError(f"Controller configuration or command policy differs for {directory}")
        overrides = manifest["overrides"]
        methods = [cfg["name"] for cfg in manifest["methods"]]
        if tuple(methods) != METHODS:
            raise ValueError(f"Unexpected methods in {directory}")
        n_trials = 0
        for scenario in manifest["scenarios"]:
            known = scenario_configs.setdefault(scenario["name"], scenario)
            if known != scenario:
                raise ValueError(f'Scenario config differs for {scenario["name"]}')
            for speed, noise, seed in product(
                overrides["speed"] or scenario["speeds"], overrides["noise"] or scenario["noise_std"],
                overrides["seed"] or scenario["seeds"],
            ):
                key = scenario["name"], speed, noise, seed
                if key in conditions:
                    raise ValueError(f"Duplicate trial condition {key}")
                entries = {}
                for method in methods:
                    stem = trial_path(directory, method, *key)
                    summary = json.loads(stem.with_name(stem.name + ".json").read_text())
                    identity = tuple(summary[k] for k in ("scenario", "speed", "noise_std", "seed", "method", "git_sha"))
                    if identity != (*key, method, manifest["git_sha"]):
                        raise ValueError(f"Unexpected metadata for {stem}")
                    with np.load(stem.with_name(stem.name + ".npz")) as arrays:
                        if summarize(arrays, summary) != summary:
                            raise ValueError(f"Summary differs from telemetry for {stem}")
                        failed = ~arrays["solve_success"]
                        if np.any(arrays["u"][failed] != 0):
                            raise ValueError(f"Failed solve used nonzero fallback for {stem}")
                        entries[method] = {
                            "summary": summary, "solve_time": arrays["solve_time"],
                            "failed": failed, "measured": arrays["obstacle_meas"], "truth": arrays["obstacle_true"],
                        }
                    n_trials += 1
                common = min(len(trial["truth"]) for trial in entries.values())
                reference = entries["mpc"]
                for trial in entries.values():
                    np.testing.assert_array_equal(trial["truth"][:common], reference["truth"][:common])
                    np.testing.assert_array_equal(trial["measured"][:common], reference["measured"][:common])
                conditions[key] = entries
        if n_trials != manifest["trial_count"]:
            raise ValueError(f"Expected {manifest['trial_count']} trials in {directory}, found {n_trials}")
    if len(all_shas) != 1:
        raise ValueError("Compared inputs must share one evaluated commit")
    return conditions


def aggregate(trials):
    summaries = [trial["summary"] for trial in trials]
    solve_time = np.concatenate([trial["solve_time"] for trial in trials])
    failed = np.concatenate([trial["failed"] for trial in trials])
    missed = np.concatenate([trial["solve_time"] > trial["summary"]["dt"] for trial in trials])
    clearances = [s["min_clearance"] for s in summaries]
    completion = [s["completion_time"] for s in summaries if s["completion_time"] is not None]
    return {
        "trials": len(trials), "collision_trials": sum(s["collision"] for s in summaries),
        "collision_steps": sum(s["collision_steps"] for s in summaries),
        "worst_clearance_cm": 100 * min(clearances),
        "p05_clearance_cm": 100 * float(np.percentile(clearances, 5)),
        "median_clearance_cm": 100 * float(np.median(clearances)),
        "completed_trials": len(completion),
        "goals_fraction": sum(s["goals_reached"] for s in summaries) / sum(s["n_goals"] for s in summaries),
        "median_completion_s": float(np.median(completion)) if completion else None,
        "control_steps": len(solve_time), "failed_solves": int(failed.sum()),
        "deadline_misses": int(missed.sum()), "late_commands_applied": int((missed & ~failed).sum()),
        "mean_solve_ms": 1000 * float(solve_time.mean()), "p95_solve_ms": 1000 * float(np.percentile(solve_time, 95)),
    }


def write_rows(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw_bars(ax, rows, metric, label, denominator=None, reference=None):
    scenarios = list(dict.fromkeys(row["scenario"] for row in rows))
    centers = np.arange(len(scenarios))
    for i, method in enumerate(METHODS):
        selected = [next(row for row in rows if row["method"] == method and row["scenario"] == scenario)
                    for scenario in scenarios]
        values = [row[metric] if denominator is None else 100 * row[metric] / row[denominator]
                  for row in selected]
        present = [value is not None for value in values]
        bar = ax.bar(centers[present] + (i - 1.5) * 0.18, np.asarray(values, dtype=float)[present],
                     width=0.16, color=COLORS[i], label=LABELS[i])
        ax.bar_label(bar, fmt="%.1f", fontsize=9, padding=3)
        for x in centers[np.logical_not(present)] + (i - 1.5) * 0.18:
            ax.annotate("n/a", (x, 0), ha="center", xytext=(0, 5), textcoords="offset points", fontsize=8)
    if reference is not None:
        ax.axhline(reference, color="#526477", ls="--", lw=1)
    ax.set_xticks(centers, [SCENARIO_LABELS.get(name, name) for name in scenarios])
    ax.set_title(label, loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.margins(y=0.21)


def save_panels(out, rows, name, title, panels, note):
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.2))
    for axis, panel in zip(axes.flat, panels):
        draw_bars(axis, rows, *panel)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle(title, fontsize=20, x=0.07, y=0.98, ha="left")
    fig.legend(handles, labels, ncol=4, loc="upper left", bbox_to_anchor=(0.059, 0.94), frameon=False)
    fig.text(0.07, 0.025, note, fontsize=9, color="#44546A")
    fig.subplots_adjust(left=0.07, right=0.97, top=0.83, bottom=0.10, wspace=0.25, hspace=0.44)
    fig.savefig(out / f"{name}.png", dpi=150)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    conditions = read_matched(args.input)
    args.out.mkdir(parents=True, exist_ok=True)
    scenarios = sorted({key[0] for key in conditions})
    rows = [
        {"scenario": scenario, "method": method,
         **aggregate([entries[method] for key, entries in conditions.items() if key[0] == scenario])}
        for scenario in scenarios for method in METHODS
    ]
    plans = sorted({key[:3] for key in conditions})
    cells = [
        {"scenario": scenario, "speed": speed, "noise_std": noise, "method": method,
         **aggregate([entries[method] for key, entries in conditions.items() if key[:3] == (scenario, speed, noise)])}
        for scenario, speed, noise in plans for method in METHODS
    ]
    trials = [trial["summary"] for entries in conditions.values() for trial in entries.values()]
    write_rows(args.out / "summary.csv", rows)
    write_rows(args.out / "by_speed_and_noise.csv", cells)
    write_rows(args.out / "all_trials.csv", trials)
    sample_counts = {name: sum(key[0] == name for key in conditions) for name in scenarios}
    counts = ", ".join(
        f'{SCENARIO_LABELS.get(name, name)} — {count} {"trial" if count == 1 else "trials"} per method'
        for name, count in sample_counts.items()
    )
    clearance_label = (
        "Minimum true clearance (cm)" if max(sample_counts.values()) == 1
        else "5th percentile of minimum true clearance (cm)"
    )
    save_panels(args.out, rows, "safety", "Collision, clearance and task completion", (
        ("collision_trials", "Trials with contact (%)", "trials"),
        ("p05_clearance_cm", clearance_label, None, 0),
        ("completed_trials", "Trials completing all goals (%)", "trials"),
        ("median_completion_s", "Median completion time, successful trials (s)"),
    ), counts)
    save_panels(args.out, rows, "timing", "Solver timing and command fallback", (
        ("p95_solve_ms", "95th percentile solve time (ms)", None, 50),
        ("failed_solves", "Solver failures / zero-velocity fallback (%)", "control_steps"),
        ("deadline_misses", "Solves exceeding 50 ms (%)", "control_steps"),
        ("late_commands_applied", "Late successful commands applied (%)", "control_steps"),
    ), counts + ". Timing rates use control steps.")
    print(f"Verified {len(conditions)} matched conditions and exported {len(trials)} trials")


if __name__ == "__main__":
    main()
