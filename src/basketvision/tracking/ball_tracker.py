"""Link per-frame ball detections into reviewable tracks (TASK 012).

Pure functions over in-memory detections; no video access.

* **Camera compensation.** Detections are tracked in coordinates with the
  cumulative camera translation (phase correlation, ``camera_motion``)
  removed, so a pan is not mistaken for ball motion and a floor mark stays
  still. Frames whose shift is unreliable contribute no translation and are
  flagged.
* **Association.** Greedy matching of detections to active tracks around a
  constant-velocity prediction, inside a gate that grows with the time since
  the track's last observation; pairs are taken in order of distance relative
  to the gate. A match whose implied speed from the
  last observation exceeds ``max_speed_px_per_sec`` is rejected as an
  implausible jump; the detection starts a new track instead. A gap longer
  than one frame and ``weak_max_gap_sec`` is only bridged when both the last
  observation and the new detection reach ``confident_confidence`` (D015:
  below it about half are balls), so weak false positives can neither be
  chained into a fictitious trajectory nor absorb a distant ball.
* **Gaps.** A track ends after ``max_gap_sec`` without detections. Inside a
  track, only gaps up to ``max_interpolation_gap_sec`` are filled, by linear
  interpolation between the two real observations, and every filled point is
  flagged ``interpolated``. Nothing is extrapolated past the ends of a track.
* **Track classes.** ``noise`` (fewer than ``min_track_observations``),
  ``static`` (90th percentile of the camera-compensated speed at most
  ``static_max_p90_speed_px_per_sec``: bench objects, floor marks; a ball held
  still but carried or dribbled exceeds it), ``ball`` otherwise.
* **Per-frame ball.** Among ``ball`` tracks present at a frame, an observation
  beats an interpolation, then the track with the larger summed confidence
  wins; other ``ball`` tracks at the same frame are counted as competing
  candidates so ambiguity stays visible.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import pairwise
from typing import Any

from basketvision.tracking.ball_config import BallTrackerConfig

Box = tuple[float, float, float, float]


class TrackClass(StrEnum):
    BALL = "ball"
    STATIC = "static"
    NOISE = "noise"


class PointStatus(StrEnum):
    OBSERVED = "observed"
    INTERPOLATED = "interpolated"


class FrameBallStatus(StrEnum):
    OBSERVED = "observed"
    INTERPOLATED = "interpolated"
    MISSING = "missing"


@dataclass(frozen=True)
class FrameInput:
    decode_index: int
    time_sec: float
    # Content displacement from the previous frame (source px), or None.
    camera_shift_px: tuple[float, float] | None
    camera_response: float | None
    balls: tuple[tuple[Box, float], ...]  # (xyxy box, confidence)


@dataclass
class _Track:
    track_id: int
    # (frame position, image box, compensated centre, confidence)
    observations: list[tuple[int, Box, tuple[float, float], float]] = field(
        default_factory=list
    )
    velocity: tuple[float, float] = (0.0, 0.0)  # compensated px/s
    rejected_jumps: int = 0


def _centre(box: Box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _iou(a: Box, b: Box) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _deduplicate(balls: Sequence[tuple[Box, float]]) -> list[tuple[Box, float]]:
    """Drop lower-confidence boxes overlapping a kept one (IoU > 0.5)."""
    kept: list[tuple[Box, float]] = []
    for box, confidence in sorted(balls, key=lambda item: -item[1]):
        if all(_iou(box, other) <= 0.5 for other, _ in kept):
            kept.append((box, confidence))
    return kept


def camera_offsets(
    frames: Sequence[FrameInput], config: BallTrackerConfig
) -> tuple[list[tuple[float, float]], list[bool]]:
    """Cumulative content offset per frame and whether its shift was reliable."""
    offsets: list[tuple[float, float]] = []
    reliable: list[bool] = []
    ox = oy = 0.0
    for position, frame in enumerate(frames):
        ok = position == 0 or (
            frame.camera_shift_px is not None
            and frame.camera_response is not None
            and frame.camera_response >= config.camera_min_response
        )
        if position > 0 and ok and config.camera_compensation:
            assert frame.camera_shift_px is not None
            ox += frame.camera_shift_px[0]
            oy += frame.camera_shift_px[1]
        offsets.append((ox, oy))
        reliable.append(ok)
    return offsets, reliable


def _link(
    frames: Sequence[FrameInput],
    offsets: Sequence[tuple[float, float]],
    config: BallTrackerConfig,
) -> list[_Track]:
    tracks: list[_Track] = []
    active: list[_Track] = []
    for position, frame in enumerate(frames):
        ox, oy = offsets[position]
        detections = [
            (box, conf, (_centre(box)[0] - ox, _centre(box)[1] - oy))
            for box, conf in _deduplicate(
                [b for b in frame.balls if b[1] >= config.min_confidence]
            )
        ]
        active = [
            t
            for t in active
            if frame.time_sec - frames[t.observations[-1][0]].time_sec
            <= config.max_gap_sec
        ]
        pairs: list[tuple[float, int, int]] = []
        for ti, track in enumerate(active):
            last_position, _, last_centre, _ = track.observations[-1]
            dt = frame.time_sec - frames[last_position].time_sec
            predicted = (
                last_centre[0] + track.velocity[0] * dt,
                last_centre[1] + track.velocity[1] * dt,
            )
            gate = config.gate_px + config.gate_growth_px_per_sec * dt
            # A detection in the very next frame never bridges a gap. Longer
            # gaps may only be bridged between two confident observations.
            short_gap = position - last_position == 1 or dt <= config.weak_max_gap_sec
            last_confident = track.observations[-1][3] >= config.confident_confidence
            for di, (_, conf, centre) in enumerate(detections):
                confident = conf >= config.confident_confidence and last_confident
                if not short_gap and not confident:
                    continue
                distance = math.dist(predicted, centre)
                if distance > gate:
                    continue
                if math.dist(last_centre, centre) / dt > config.max_speed_px_per_sec:
                    track.rejected_jumps += 1
                    continue
                # Cost relative to each track's own gate, so a track that just
                # missed a few frames is not out-bid by a nearby fresh track.
                pairs.append((distance / gate, ti, di))
        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        for _, ti, di in sorted(pairs):
            if ti in used_tracks or di in used_detections:
                continue
            used_tracks.add(ti)
            used_detections.add(di)
            track = active[ti]
            box, conf, centre = detections[di]
            last_position, _, last_centre, _ = track.observations[-1]
            dt = frame.time_sec - frames[last_position].time_sec
            track.velocity = (
                (centre[0] - last_centre[0]) / dt,
                (centre[1] - last_centre[1]) / dt,
            )
            track.observations.append((position, box, centre, conf))
        for di, (box, conf, centre) in enumerate(detections):
            if di in used_detections:
                continue
            track = _Track(track_id=len(tracks) + 1)
            track.observations.append((position, box, centre, conf))
            tracks.append(track)
            active.append(track)
    return tracks


def _speeds(track: _Track, frames: Sequence[FrameInput]) -> list[float]:
    """Camera-compensated speeds (px/s) between consecutive observations."""
    return [
        math.dist(a[2], b[2]) / (frames[b[0]].time_sec - frames[a[0]].time_sec)
        for a, b in pairwise(track.observations)
    ]


def _classify(
    track: _Track, frames: Sequence[FrameInput], config: BallTrackerConfig
) -> tuple[TrackClass, dict[str, Any]]:
    obs = track.observations
    speeds = sorted(_speeds(track, frames))
    p90 = speeds[min(len(speeds) - 1, round(0.9 * (len(speeds) - 1)))] if speeds else 0
    stats = {
        "duration_sec": round(
            frames[obs[-1][0]].time_sec - frames[obs[0][0]].time_sec, 3
        ),
        "median_speed_px_per_sec": round(statistics.median(speeds), 1)
        if speeds
        else None,
        "p90_speed_px_per_sec": round(p90, 1) if speeds else None,
    }
    if len(obs) < config.min_track_observations:
        return TrackClass.NOISE, stats
    if p90 <= config.static_max_p90_speed_px_per_sec:
        return TrackClass.STATIC, stats
    return TrackClass.BALL, stats


def _points(
    track: _Track,
    frames: Sequence[FrameInput],
    offsets: Sequence[tuple[float, float]],
    config: BallTrackerConfig,
) -> list[dict[str, Any]]:
    points: list[dict[str, Any]] = []
    for (p0, box0, c0, conf0), (p1, box1, c1, _) in pairwise(track.observations):
        points.append(_point(frames[p0], p0, box0, conf0, PointStatus.OBSERVED))
        t0, t1 = frames[p0].time_sec, frames[p1].time_sec
        if p1 - p0 <= 1 or t1 - t0 > config.max_interpolation_gap_sec:
            continue
        w0, h0 = box0[2] - box0[0], box0[3] - box0[1]
        w1, h1 = box1[2] - box1[0], box1[3] - box1[1]
        for position in range(p0 + 1, p1):
            a = (frames[position].time_sec - t0) / (t1 - t0)
            cx = c0[0] + a * (c1[0] - c0[0]) + offsets[position][0]
            cy = c0[1] + a * (c1[1] - c0[1]) + offsets[position][1]
            w, h = w0 + a * (w1 - w0), h0 + a * (h1 - h0)
            box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
            points.append(
                _point(frames[position], position, box, None, PointStatus.INTERPOLATED)
            )
    p, box, _, conf = track.observations[-1]
    points.append(_point(frames[p], p, box, conf, PointStatus.OBSERVED))
    return points


def _point(
    frame: FrameInput,
    position: int,
    box: Box,
    confidence: float | None,
    status: PointStatus,
) -> dict[str, Any]:
    return {
        "position": position,
        "decode_index": frame.decode_index,
        "source_time_sec": frame.time_sec,
        "status": status.value,
        "box": [round(v, 1) for v in box],
        "confidence": None if confidence is None else round(confidence, 4),
    }


def track_balls(
    frames: Sequence[FrameInput], config: BallTrackerConfig
) -> dict[str, Any]:
    """Tracks and the per-frame ball choice for one ordered run of frames."""
    if any(b.time_sec <= a.time_sec for a, b in pairwise(frames)):
        raise ValueError("frames must be in strictly increasing time order")
    offsets, reliable = camera_offsets(frames, config)
    raw_tracks = _link(frames, offsets, config)

    tracks: list[dict[str, Any]] = []
    for raw in raw_tracks:
        track_class, stats = _classify(raw, frames, config)
        confidences = [o[3] for o in raw.observations]
        points = _points(raw, frames, offsets, config)
        tracks.append(
            {
                "track_id": raw.track_id,
                "class": track_class.value,
                "start_sec": frames[raw.observations[0][0]].time_sec,
                "end_sec": frames[raw.observations[-1][0]].time_sec,
                "observations": len(raw.observations),
                "interpolated": sum(
                    1 for p in points if p["status"] == PointStatus.INTERPOLATED
                ),
                "confidence_sum": round(sum(confidences), 4),
                "confidence_mean": round(statistics.fmean(confidences), 4),
                "rejected_jumps": raw.rejected_jumps,
                **stats,
                "points": points,
            }
        )

    per_frame: list[dict[str, Any]] = []
    present: list[list[tuple[dict[str, Any], dict[str, Any]]]] = [[] for _ in frames]
    for track in tracks:
        if track["class"] != TrackClass.BALL:
            continue
        for point in track["points"]:
            present[point["position"]].append((track, point))
    for position, frame in enumerate(frames):
        candidates = present[position]
        record: dict[str, Any] = {
            "decode_index": frame.decode_index,
            "source_time_sec": frame.time_sec,
            "camera_reliable": reliable[position],
            "status": FrameBallStatus.MISSING.value,
            "track_id": None,
            "box": None,
            "confidence": None,
            "competing_tracks": 0,
        }
        if candidates:
            track, point = max(
                candidates,
                key=lambda item: (
                    item[1]["status"] == PointStatus.OBSERVED,
                    item[0]["confidence_sum"],
                ),
            )
            record |= {
                "status": point["status"],
                "track_id": track["track_id"],
                "box": point["box"],
                "confidence": point["confidence"],
                "competing_tracks": len(candidates) - 1,
            }
        per_frame.append(record)
    return {
        "camera_offsets_px": [[round(x, 1), round(y, 1)] for x, y in offsets],
        "tracks": tracks,
        "frames": per_frame,
    }
