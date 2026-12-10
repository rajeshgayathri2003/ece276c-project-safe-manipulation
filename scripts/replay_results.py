"""Replay one matched set of saved PyBullet commands in a labeled four-panel video."""

import argparse
import json
from pathlib import Path
from shutil import which
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pybullet as p

from plot_results import COLORS, LABELS, SCENARIO_LABELS
from run_sweep import METHODS
from safe_manipulation.evaluation.artifacts import load_summary, trial_path
from safe_manipulation.sim.obstacle_trajectories import make_trajectory
from safe_manipulation.sim.panda_env import PandaEnv

WIDTH, VIEW_HEIGHT = 640, 330
HEADER, FOOTER, BANNER = 36, 54, 76
HEIGHT = HEADER + VIEW_HEIGHT + FOOTER


class ReplayPanel:
    def __init__(self, base, trajectory, stem, label, color):
        self.summary = load_summary(stem)
        with np.load(stem.with_name(stem.name + ".npz")) as arrays:
            self.log = dict(arrays)
        self.label, self.color = label, color
        self.dt = base["control"]["dt"]
        self.goals = np.asarray(base["task"]["goals"])
        self.trajectory = trajectory
        self.env = PandaEnv(base["obstacle"]["radius"], self.dt, base["sim"]["physics_dt"])
        self.env.reset(np.asarray(base["task"]["q_init"]), trajectory.position(0.0))
        # Draw a visual floor only. The replay uses the original headless collision setup.
        floor = p.createVisualShape(
            p.GEOM_BOX, halfExtents=[8, 8, 0.015], rgbaColor=[0.72, 0.76, 0.81, 1],
            physicsClientId=self.env.client,
        )
        p.createMultiBody(0, -1, floor, [0, 0, -0.026], physicsClientId=self.env.client)
        self.view = p.computeViewMatrixFromYawPitchRoll([0.30, 0.03, 0.35], 1.45, 48, -24, 0, 2)
        self.projection = p.computeProjectionMatrixFOV(44, WIDTH / VIEW_HEIGHT, 0.05, 10)

    def frame(self, step, title_font, text_font):
        log = self.log
        index = min(step, len(log["t"]) - 1)
        time = log["t"][index]
        finished = step >= len(log["t"])
        if not finished:
            np.testing.assert_allclose(self.env.joint_state()[0], log["q"][index], atol=1e-10, rtol=0)
            self.env.show_goal(self.goals[log["goal_index"][index]])
            gap = self.env.step(log["u"][index], self.trajectory, time - self.dt)
            np.testing.assert_allclose(gap, log["clearance"][index], atol=1e-10, rtol=0)

        _, _, rgba, _, _ = p.getCameraImage(
            WIDTH, VIEW_HEIGHT, self.view, self.projection, shadow=1,
            lightDirection=[1, -1, 3], renderer=p.ER_TINY_RENDERER,
            physicsClientId=self.env.client,
        )
        frame = Image.new("RGB", (WIDTH, HEIGHT), "#F4F7FA")
        pixels = np.asarray(rgba, dtype=np.uint8).reshape(VIEW_HEIGHT, WIDTH, 4)
        frame.paste(Image.fromarray(pixels).convert("RGB"), (0, HEADER))
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, 0, WIDTH, HEADER), fill=self.color)
        draw.text((14, 7), self.label, "#FFFFFF", font=title_font)
        gap_cm = 100 * log["clearance"][index]
        reached = np.searchsorted(log["goal_reached_times"], time + 1e-9, side="right")
        status, status_color = "command applied", "#304456"
        if finished:
            status = "trial finished"
        elif not log["solve_success"][index]:
            status, status_color = "zero-velocity fallback", "#9D2527"
        elif log["solve_time"][index] > self.dt:
            status, status_color = "late command applied", "#8E4D11"
        details = f"{time:.2f} s   |   goals {reached}/{len(self.goals)}   |   interval clearance {gap_cm:+.2f} cm"
        draw.text((14, HEIGHT - 47), details, "#182A3B", font=text_font)
        draw.text((14, HEIGHT - 25), status, status_color, font=text_font)
        if gap_cm <= 0:
            draw.text((WIDTH - 118, HEIGHT - 25), "CONTACT", "#9D2527", font=text_font)
        return frame

    def close(self):
        self.env.close()


def ffmpeg_path():
    binary = which("ffmpeg")
    if binary:
        return binary
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError as exc:
        raise SystemExit("Install FFmpeg or the project replay extra.") from exc
    return get_ffmpeg_exe()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="sweep shard containing manifest.json")
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--speed", type=float, required=True)
    parser.add_argument("--noise", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="output MP4")
    args = parser.parse_args()
    manifest = json.loads((args.input / "manifest.json").read_text())
    config = next(s for s in manifest["scenarios"] if s["name"] == args.scenario)
    base = manifest["base"]
    trajectory = make_trajectory(config["trajectory"], args.speed)
    fps = 1 / base["control"]["dt"]
    title_font, text_font = ImageFont.load_default(size=20), ImageFont.load_default(size=16)
    heading_font = ImageFont.load_default(size=29)
    display_name = SCENARIO_LABELS.get(args.scenario, args.scenario)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_name(args.out.stem + ".partial.mp4")
    panels = []
    try:
        for method, label, color in zip(METHODS, LABELS, COLORS):
            stem = trial_path(args.input, method, args.scenario, args.speed, args.noise, args.seed)
            panels.append(ReplayPanel(base, trajectory, stem, label, color))
        n_frames = max(len(panel.log["t"]) for panel in panels)
        worst = min(panels, key=lambda panel: panel.log["clearance"].min())
        snapshot_frame = int(worst.log["clearance"].argmin())
        dimensions = (2 * WIDTH, 2 * HEIGHT + BANNER)
        command = [
            ffmpeg_path(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{dimensions[0]}x{dimensions[1]}", "-r", str(fps), "-i", "-", "-an",
            "-threads", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(partial),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for frame_index in range(n_frames):
                frame = Image.new("RGB", dimensions, "#17283A")
                draw = ImageDraw.Draw(frame)
                draw.text((18, 8), display_name, "#FFFFFF", font=heading_font)
                details = (
                    f"{args.speed:g} m/s   |   {100 * args.noise:g} cm noise   |   seed {args.seed}   |   "
                    f"{(frame_index + 1) / fps:.2f} s   |   red obstacle, green goal"
                )
                draw.text((20, 46), details, "#E0EAF5", font=text_font)
                for i, panel in enumerate(panels):
                    frame.paste(panel.frame(frame_index, title_font, text_font),
                                ((i % 2) * WIDTH, BANNER + (i // 2) * HEIGHT))
                encoder.stdin.write(frame.tobytes())
                if frame_index == snapshot_frame:
                    frame.save(args.out.with_suffix(".png"))
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg failed to encode replay")
        partial.replace(args.out)
        print(f"Verified states and clearance in four replays and encoded {n_frames} frames to {args.out}")
    finally:
        for panel in panels:
            panel.close()


if __name__ == "__main__":
    main()
