"""Appearance-aware player tracker (TASK 026, D037).

ByteTrack-style two-stage association in camera-compensated coordinates,
with the jersey colour (``players.appearance``) as a second cue:

1. Predict each track's compensated box from its last observation and a
   smoothed velocity (constant velocity, no Kalman filter).
2. Confident detections are matched to every live track (tracked or lost
   within the buffer) by Hungarian assignment on
   ``(1 - w) * (1 - IoU) + w * appearance_distance``, gated by appearance
   distance, and by IoU or a centre distance that grows while a track is
   lost (re-identification after occlusion).
3. Weak detections can only continue tracks seen in the previous frame,
   with the same appearance gate and a stricter IoU.
4. Unmatched confident detections start tentative tracks, confirmed after
   ``confirm_frames`` consecutive matches; the tentative points are kept.

A track's appearance is a running average updated only from detections that
do not overlap another detection, so an occluder's jersey does not leak into
it. Every stored point is an observed detection box.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import Field
from scipy.optimize import linear_sum_assignment

from basketvision.config import StrictConfig
from basketvision.players.appearance import TorsoRegion, appearance_distance

INFEASIBLE = 1e6


class AppearanceTrackerConfig(StrictConfig):
    torso: TorsoRegion = TorsoRegion()
    bins: tuple[int, int, int] = (8, 4, 4)
    high_confidence: float = Field(gt=0, lt=1)
    appearance_weight: float = Field(ge=0, le=1)
    max_appearance_distance: float = Field(gt=0, le=1)
    min_iou: float = Field(ge=0, lt=1)
    weak_min_iou: float = Field(ge=0, lt=1)
    max_centre_distance_box_heights: float = Field(gt=0)
    lost_gate_growth_per_frame: float = Field(ge=0)
    lost_buffer_frames: int = Field(ge=1)
    confirm_frames: int = Field(ge=1)
    appearance_update: float = Field(gt=0, le=1)
    occlusion_iou: float = Field(gt=0, le=1)
    velocity_smoothing: float = Field(ge=0, lt=1)
    max_prediction_frames: int = Field(ge=0)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


@dataclass
class _Track:
    local_id: int
    box: np.ndarray  # last observed compensated box
    appearance: np.ndarray | None
    last_frame: int
    hits: int = 1
    confirmed: bool = False
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    detections: list[tuple[int, int]] = field(default_factory=list)  # (frame, det)

    def predicted(self, frame: int, max_frames: int) -> np.ndarray:
        dx, dy = self.velocity * min(frame - self.last_frame, max_frames)
        return self.box + np.array([dx, dy, dx, dy])


class AppearanceTracker:
    def __init__(self, config: AppearanceTrackerConfig) -> None:
        self.config = config
        self.tracks: list[_Track] = []
        self.finished: list[_Track] = []
        self._next_id = 1
        self.frame = -1
        self._boxes: list[np.ndarray] = []
        self._appearances: list[np.ndarray | None] = []

    def _new_track(self, index: int) -> _Track:
        """A tentative track for detection ``index`` of the current frame."""
        return _Track(
            local_id=0,
            box=self._boxes[index],
            appearance=self._appearances[index],
            last_frame=self.frame,
        )

    def _lost_buffer(self, track: _Track) -> int:
        """Frames a lost track stays matchable (subclasses may extend it)."""
        return self.config.lost_buffer_frames

    def _appearance_cost(
        self, a: np.ndarray | None, b: np.ndarray | None
    ) -> float | None:
        """Appearance term of the cost, or None when the two cannot match."""
        distance = appearance_distance(a, b)
        return None if distance > self.config.max_appearance_distance else distance

    def _cost(self, track: _Track, index: int, weak: bool) -> float:
        config = self.config
        box, appearance = self._boxes[index], self._appearances[index]
        app = self._appearance_cost(track.appearance, appearance)
        if app is None:
            return INFEASIBLE
        predicted = track.predicted(self.frame, config.max_prediction_frames)
        overlap = iou(predicted, box)
        if weak:
            if overlap < config.weak_min_iou:
                return INFEASIBLE
        elif overlap < config.min_iou:
            height = max(predicted[3] - predicted[1], box[3] - box[1], 1.0)
            centre_a = (predicted[:2] + predicted[2:]) / 2
            centre_b = (box[:2] + box[2:]) / 2
            lost_for = self.frame - track.last_frame - 1
            gate = config.max_centre_distance_box_heights + (
                config.lost_gate_growth_per_frame * lost_for
            )
            if np.linalg.norm(centre_a - centre_b) / height > gate:
                return INFEASIBLE
        weight = config.appearance_weight
        return (1 - weight) * (1 - overlap) + weight * app

    def _match(
        self, tracks: list[_Track], indices: list[int], weak: bool
    ) -> list[tuple[_Track, int]]:
        if not tracks or not indices:
            return []
        cost = np.array([[self._cost(t, i, weak) for i in indices] for t in tracks])
        rows, cols = linear_sum_assignment(cost)
        return [
            (tracks[r], indices[c])
            for r, c in zip(rows, cols, strict=True)
            if cost[r, c] < INFEASIBLE
        ]

    def update(
        self,
        boxes: list[np.ndarray],
        confidences: list[float],
        appearances: list[np.ndarray | None],
    ) -> None:
        """Advance one frame with compensated boxes of that frame."""
        config = self.config
        self.frame += 1
        self._boxes, self._appearances = boxes, appearances
        alive = []
        for track in self.tracks:
            if self.frame - track.last_frame > self._lost_buffer(track):
                if track.confirmed:
                    self.finished.append(track)
            else:
                alive.append(track)
        self.tracks = alive

        high = [i for i, c in enumerate(confidences) if c >= config.high_confidence]
        low = [i for i, c in enumerate(confidences) if c < config.high_confidence]
        matches = self._match(self.tracks, high, weak=False)
        matched_tracks = {id(t) for t, _ in matches}
        recent = [
            t
            for t in self.tracks
            if id(t) not in matched_tracks and t.last_frame == self.frame - 1
        ]
        matches += self._match(recent, low, weak=True)

        occluded = {
            i
            for i in range(len(boxes))
            for j in range(len(boxes))
            if i != j and iou(boxes[i], boxes[j]) >= config.occlusion_iou
        }
        used = set()
        for track, index in matches:
            used.add(index)
            box = boxes[index]
            gap = self.frame - track.last_frame
            step = ((box[:2] + box[2:]) / 2 - (track.box[:2] + track.box[2:]) / 2) / gap
            s = config.velocity_smoothing
            track.velocity = s * track.velocity + (1 - s) * step
            track.box = box
            consecutive = gap == 1
            track.hits = track.hits + 1 if consecutive else 1
            track.last_frame = self.frame
            track.detections.append((self.frame, index))
            if track.hits >= config.confirm_frames:
                track.confirmed = True
            if index not in occluded and appearances[index] is not None:
                if track.appearance is None:
                    track.appearance = appearances[index]
                else:
                    a = config.appearance_update
                    track.appearance = (1 - a) * track.appearance + a * appearances[
                        index
                    ]
        # Tentative tracks that missed a frame are dropped.
        self.tracks = [
            t for t in self.tracks if t.confirmed or t.last_frame == self.frame
        ]
        for index in high:
            if index in used:
                continue
            track = self._new_track(index)
            track.local_id = self._next_id
            track.detections.append((self.frame, index))
            track.confirmed = config.confirm_frames <= 1
            self._next_id += 1
            self.tracks.append(track)

    def results(self) -> list[_Track]:
        """Confirmed tracks (finished and still alive), by ID."""
        done = self.finished + [t for t in self.tracks if t.confirmed]
        return sorted(done, key=lambda t: t.local_id)


def run_appearance_tracker(
    frames: list[list[dict[str, Any]]],
    offsets: list[tuple[float, float]],
    config: AppearanceTrackerConfig,
) -> list[list[tuple[int, int]]]:
    """Track per-frame detections (each with ``bbox_xyxy``, confidence and an
    optional ``appearance``); returns, per track, its (frame, detection) pairs."""
    tracker = AppearanceTracker(config)
    for detections, (ox, oy) in zip(frames, offsets, strict=True):
        shift = np.array([ox, oy, ox, oy], dtype=float)
        tracker.update(
            [np.array(d["bbox_xyxy"], dtype=float) - shift for d in detections],
            [d["detection_confidence"] for d in detections],
            [d.get("appearance") for d in detections],
        )
    return [t.detections for t in tracker.results()]
