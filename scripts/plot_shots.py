"""Draw the ball path relative to the rim for every shot of a pipeline run.

usage: uv run python scripts/plot_shots.py RUN_DIRECTORY OUTPUT.svg
"""

from __future__ import annotations

import json
import sys
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt
import yaml

INK, MUTED, RIM, BALL = "#1f2328", "#59636e", "#8c959f", "#2a78d6"
BEFORE_SEC, AFTER_SEC = 0.9, 0.6
MAX_GAP_SEC = 0.15  # longer gaps are not joined: the ball was not seen
RIM_CONFIG = Path(__file__).parents[1] / "configs" / "shot_candidates.yaml"
CAPTIONS = {
    "exit_through_net": "through the rim, out through the net",
    "exit_outside_net": "seen leaving outside the net",
    "lost_at_rim": "ball lost at the rim",
}


def shot_time(shot: dict) -> float:
    return shot["rim_height_crossing_sec"] or shot["closest_observed_sec"]


def ball_path(hoop: dict, ball: dict, centre: float) -> list[tuple[float, ...]]:
    """Time and observed ball centre in rim widths from the rim point (y down)."""
    fraction = yaml.safe_load(RIM_CONFIG.read_text())["rim_y_fraction"]
    rims = {f["decode_index"]: f["box"] for f in hoop["frames"]}
    path = []
    for frame in ball["frames"]:
        rim = rims.get(frame["decode_index"])
        time = frame["source_time_sec"]
        if (
            rim is None
            or frame["status"] != "observed"
            or not -BEFORE_SEC <= time - centre <= AFTER_SEC
        ):
            continue
        x1, y1, x2, y2 = frame["box"]
        width = rim["x2"] - rim["x1"]
        rim_y = rim["y1"] + fraction * (rim["y2"] - rim["y1"])
        dx = ((x1 + x2) / 2 - (rim["x1"] + rim["x2"]) / 2) / width
        path.append((time, dx, ((y1 + y2) / 2 - rim_y) / width))
    return path


def main(run: Path, output: Path) -> None:
    hoop = json.loads((run / "01_hoop_track/hoop_track.json").read_text())
    ball = json.loads((run / "03_ball_track/ball_tracks.json").read_text())
    shots = [
        s
        for s in json.loads((run / "07_shots/shots.json").read_text())["shots"]
        if s["decision"] != "not_a_shot"
    ]
    plt.rcParams.update({"font.family": "sans-serif", "svg.hashsalt": "basketvision"})
    figure, axes = plt.subplots(3, 3, figsize=(9, 9), sharex=True, sharey=True)
    for axis, shot in zip(axes.flat, shots, strict=True):
        path = ball_path(hoop, ball, shot_time(shot))
        axis.plot([-0.5, 0.5], [0, 0], color=RIM, linewidth=4)
        axis.plot([-0.5, -0.3], [0, 0.9], color=RIM, linewidth=1)
        axis.plot([0.5, 0.3], [0, 0.9], color=RIM, linewidth=1)
        for (t0, x0, y0), (t1, x1, y1) in pairwise(path):
            if t1 - t0 <= MAX_GAP_SEC:
                axis.plot([x0, x1], [y0, y1], color=BALL, linewidth=1, alpha=0.4)
        _, xs, ys = zip(*path, strict=True)
        axis.scatter(xs, ys, color=BALL, s=14, zorder=3)
        first = next(p for p in path if abs(p[1]) < 2.9 and -3.3 < p[2] < 2.5)
        axis.scatter(*first[1:], s=70, facecolor="white", edgecolor=BALL,
                     linewidth=1.8, zorder=4)  # fmt: skip
        caption = next(v for k, v in CAPTIONS.items() if k in shot["reasons"])
        axis.set_title(
            f"{shot['decision'].capitalize()}  ·  {shot_time(shot):.0f} s",
            loc="left", fontsize=12, fontweight="bold", color=INK, pad=20,
        )  # fmt: skip
        axis.text(0, 1.03, caption, transform=axis.transAxes, fontsize=9, color=MUTED)
        axis.set(xlim=(-3, 3), ylim=(2.6, -3.4), aspect="equal", xticks=[], yticks=[])
        for spine in axis.spines.values():
            spine.set_color("#d1d9e0")
    figure.tight_layout()
    figure.savefig(output, metadata={"Date": None}, facecolor="white")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
