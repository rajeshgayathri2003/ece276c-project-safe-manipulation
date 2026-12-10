"""Write a completed trial's telemetry before publishing its summary."""

import json
from pathlib import Path

import numpy as np

from .metrics import summarize


def trial_path(out: Path, method: str, scenario: str, speed: float, noise: float, seed: int) -> Path:
    return out / method / f"{scenario}_v{speed}_n{noise}_s{seed}"


def write_json(path: Path, data: dict) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def save_trial(path: Path, arrays: dict, metadata: dict) -> dict:
    summary = summarize(arrays, metadata)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial.npz")
    np.savez_compressed(partial, **arrays)
    partial.replace(path.with_name(path.name + ".npz"))
    write_json(path.with_name(path.name + ".json"), summary)
    return summary


def load_summary(path: Path) -> dict:
    summary = json.loads(path.with_name(path.name + ".json").read_text())
    with np.load(path.with_name(path.name + ".npz")) as arrays:
        if summarize(arrays, summary) != summary:
            raise ValueError(f"Trial telemetry and summary disagree for {path}")
    return summary
