"""Label-free diagnostics for ball detections.

Nothing here is a precision or recall measurement. Each function is a proxy
whose meaning and limits are stated explicitly, so that results can be read
before manual ball boxes exist (spec TASK 009: no invented detection metrics).
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class BallDetection:
    confidence: float
    box: Box


@dataclass(frozen=True)
class FrameBalls:
    """Ball detections of one frame; ``time_sec`` is on the source timeline."""

    time_sec: float
    balls: tuple[BallDetection, ...]

    def best(self, min_confidence: float = 0.0) -> BallDetection | None:
        eligible = [b for b in self.balls if b.confidence >= min_confidence]
        return max(eligible, key=lambda b: b.confidence) if eligible else None


def iou(a: Box, b: Box) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def _center(box: Box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def confidence_bands(
    frames: Sequence[FrameBalls], thresholds: Sequence[float]
) -> list[dict[str, float | int]]:
    """Frames with >=1 ball and total detections at or above each threshold."""
    rows = []
    for threshold in thresholds:
        detections = sum(
            1 for f in frames for b in f.balls if b.confidence >= threshold
        )
        with_ball = sum(1 for f in frames if f.best(threshold) is not None)
        rows.append(
            {
                "min_confidence": threshold,
                "frames_with_ball": with_ball,
                "frames_with_ball_ratio": with_ball / len(frames) if frames else 0.0,
                "detections": detections,
            }
        )
    return rows


def multi_ball_excess(
    frames: Sequence[FrameBalls], min_confidence: float
) -> dict[str, int | float]:
    """Lower bound on false positives assuming one game ball per frame.

    A frame with k ball detections contains at least k-1 wrong ones, unless a
    second real ball (warm-up, sideline) is visible; the bound is reported with
    that caveat. It says nothing about frames with a single wrong detection.
    """
    excess = frames_with_multiple = total = 0
    for frame in frames:
        count = sum(1 for b in frame.balls if b.confidence >= min_confidence)
        total += count
        if count > 1:
            frames_with_multiple += 1
            excess += count - 1
    return {
        "min_confidence": min_confidence,
        "detections": total,
        "frames_with_multiple": frames_with_multiple,
        "excess_detections_lower_bound": excess,
        "excess_ratio_lower_bound": excess / total if total else 0.0,
    }


@dataclass
class StaticCluster:
    first_sec: float
    last_sec: float
    anchor_box: Box
    last_box: Box
    detections: int = 0
    max_center_shift_px: float = 0.0
    confidences: list[float] = field(default_factory=list)

    @property
    def duration_sec(self) -> float:
        return self.last_sec - self.first_sec


def static_clusters(
    frames: Sequence[FrameBalls],
    *,
    min_iou: float,
    max_gap_sec: float,
    min_duration_sec: float,
    max_center_shift_px: float,
    min_fill_ratio: float = 0.0,
) -> list[StaticCluster]:
    """Groups of ball boxes that stay in place for a long time.

    A game ball is rarely still for seconds at the same pixel position, so such
    groups are *likely* fixed scene objects; a ball held still (free throw,
    stoppage) also qualifies, so clusters are candidates for visual review.
    ``min_fill_ratio`` requires the box in that share of the frames spanned by
    the cluster, so a moving ball that merely revisits a position (e.g. a
    dribble) is not mistaken for a fixed object.
    """
    frame_times = sorted(f.time_sec for f in frames)
    open_clusters: list[StaticCluster] = []
    closed: list[StaticCluster] = []
    for frame in sorted(frames, key=lambda f: f.time_sec):
        still_open = []
        for cluster in open_clusters:
            if frame.time_sec - cluster.last_sec > max_gap_sec:
                closed.append(cluster)
            else:
                still_open.append(cluster)
        open_clusters = still_open
        for ball in frame.balls:
            best: StaticCluster | None = None
            best_iou = min_iou
            for cluster in open_clusters:
                overlap = iou(cluster.last_box, ball.box)
                if overlap >= best_iou and cluster.last_sec < frame.time_sec:
                    best, best_iou = cluster, overlap
            if best is None:
                best = StaticCluster(frame.time_sec, frame.time_sec, ball.box, ball.box)
                open_clusters.append(best)
            ax, ay = _center(best.anchor_box)
            bx, by = _center(ball.box)
            best.max_center_shift_px = max(
                best.max_center_shift_px, math.hypot(bx - ax, by - ay)
            )
            best.last_sec = frame.time_sec
            best.last_box = ball.box
            best.detections += 1
            best.confidences.append(ball.confidence)
    closed.extend(open_clusters)
    return sorted(
        (
            c
            for c in closed
            if c.duration_sec >= min_duration_sec
            and c.max_center_shift_px <= max_center_shift_px
            and c.detections
            >= min_fill_ratio
            * (
                bisect.bisect_right(frame_times, c.last_sec)
                - bisect.bisect_left(frame_times, c.first_sec)
            )
        ),
        key=lambda c: c.first_sec,
    )


def window_coverage(
    frames: Sequence[FrameBalls],
    start_sec: float,
    end_sec: float,
    *,
    min_confidence: float,
    exclude: Sequence[Box] = (),
    exclude_iou: float = 0.3,
) -> dict[str, float | int | None]:
    """How continuously a ball is detected inside a time window.

    ``exclude`` drops detections overlapping known static boxes, so that a
    fixed false positive cannot make a window look covered. Coverage still does
    not prove the detected box is the shot ball.
    """
    inside = [f for f in frames if start_sec <= f.time_sec <= end_sec]
    hit_times = []
    for frame in inside:
        balls = [
            b
            for b in frame.balls
            if b.confidence >= min_confidence
            and not any(iou(b.box, box) >= exclude_iou for box in exclude)
        ]
        if balls:
            hit_times.append(frame.time_sec)
    boundaries = [start_sec, *hit_times, end_sec]
    longest_gap = max(b - a for a, b in pairwise(boundaries))
    return {
        "start_sec": start_sec,
        "end_sec": end_sec,
        "frames": len(inside),
        "frames_with_ball": len(hit_times),
        "ratio": len(hit_times) / len(inside) if inside else None,
        "longest_gap_without_ball_sec": longest_gap,
        "first_ball_sec": hit_times[0] if hit_times else None,
        "last_ball_sec": hit_times[-1] if hit_times else None,
    }


def subsample(frames: Sequence[FrameBalls], fps: float) -> list[FrameBalls]:
    """Emulate a lower sampling rate: first frame at/after each 1/fps target."""
    ordered = sorted(frames, key=lambda f: f.time_sec)
    if not ordered:
        return []
    times = [f.time_sec for f in ordered]
    chosen: list[FrameBalls] = []
    target = times[0]
    while target <= times[-1]:
        index = bisect.bisect_left(times, target - 1e-9)
        if index >= len(ordered):
            break
        if not chosen or chosen[-1] is not ordered[index]:
            chosen.append(ordered[index])
        target += 1.0 / fps
    return chosen
