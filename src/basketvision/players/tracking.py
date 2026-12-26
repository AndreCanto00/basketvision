"""Player tracking in the shot windows (TASK 026): pure parts.

Detections of one window are linked with ByteTrack from ``trackers`` (D036,
D044) in camera-compensated coordinates: every box is shifted by the
cumulative camera offset of its frame (as for the ball, D018), tracked, and
stored with its original source-pixel box. ByteTrack returns the matched
*detection* boxes, so every track point is an observed box; frames where a
track has no detection are simply absent (no predicted boxes).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import Field, ValidationError

from basketvision.config import ConfigError, StrictConfig
from basketvision.models.base import Roi
from basketvision.players.appearance_tracker import (
    AppearanceTrackerConfig,
    run_appearance_tracker,
)
from basketvision.players.probe import quantiles


class TrackingDetectionsConfig(StrictConfig):
    classes: list[str] = Field(min_length=1)
    min_confidence: float = Field(ge=0, lt=1)
    nms_iou: float = Field(gt=0, le=1)


class TrackingCameraConfig(StrictConfig):
    compensation: bool
    content_roi: Roi
    downscale: int = Field(ge=1, le=16)
    min_response: float = Field(ge=0, le=1)


class ByteTrackConfig(StrictConfig):
    track_activation_threshold: float = Field(gt=0, lt=1)
    lost_track_buffer: int = Field(ge=1)
    minimum_matching_threshold: float = Field(gt=0, le=1)
    frame_rate: float = Field(gt=0)
    minimum_consecutive_frames: int = Field(ge=1)


class TrackingAnalysisConfig(StrictConfig):
    edge_sec: float = Field(ge=0)
    duplicate_iou: float = Field(gt=0, le=1)
    short_track_sec: float = Field(ge=0)
    jump_flag_box_heights: float = Field(gt=0)


class TrackingOverlayConfig(StrictConfig):
    width_px: int = Field(ge=160)


class PlayerTrackingConfig(StrictConfig):
    schema_version: Literal["1.0"]
    method: Literal["bytetrack", "appearance"]
    detections: TrackingDetectionsConfig
    camera: TrackingCameraConfig
    bytetrack: ByteTrackConfig
    appearance: AppearanceTrackerConfig
    analysis: TrackingAnalysisConfig
    overlay: TrackingOverlayConfig

    @property
    def activation_threshold(self) -> float:
        """Confidence that starts a track in the selected method."""
        if self.method == "appearance":
            return self.appearance.high_confidence
        return self.bytetrack.track_activation_threshold


def load_player_tracking_config(path: str | Path) -> PlayerTrackingConfig:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return PlayerTrackingConfig.model_validate(payload)
    except OSError as exc:
        raise ConfigError(f"Unable to read '{config_path}': {exc}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(
            f"Invalid player tracking config '{config_path}': {exc}"
        ) from exc


@dataclass
class WindowFrame:
    decode_index: int
    source_time_sec: float
    detections: list[dict[str, Any]]
    camera_offset_px: tuple[float, float] = (0.0, 0.0)


@dataclass
class Track:
    track_id: int
    event_id: str
    points: list[dict[str, Any]] = field(default_factory=list)


def cumulative_offsets(
    shifts: list[tuple[tuple[float, float] | None, float | None]],
    config: TrackingCameraConfig,
) -> tuple[list[tuple[float, float]], list[bool]]:
    """Cumulative content offset per frame from (shift, response) pairs."""
    offsets, reliable = [], []
    ox = oy = 0.0
    for position, (shift, response) in enumerate(shifts):
        ok = position == 0 or (
            shift is not None
            and response is not None
            and response >= config.min_response
        )
        if position > 0 and ok and config.compensation:
            assert shift is not None
            ox += shift[0]
            oy += shift[1]
        offsets.append((ox, oy))
        reliable.append(ok)
    return offsets, reliable


def new_bytetrack(config: ByteTrackConfig) -> Any:
    from trackers import ByteTrackTracker

    return ByteTrackTracker(
        track_activation_threshold=config.track_activation_threshold,
        high_conf_det_threshold=config.track_activation_threshold,
        lost_track_buffer=config.lost_track_buffer,
        # The config keeps the 1 - IoU cost limit of the first version (D036).
        minimum_iou_threshold=1 - config.minimum_matching_threshold,
        frame_rate=config.frame_rate,
        minimum_consecutive_frames=config.minimum_consecutive_frames,
    )


def suppress_duplicates(
    detections: list[dict[str, Any]], iou_threshold: float
) -> list[dict[str, Any]]:
    """Class-agnostic NMS; a kept box lists the classes of the boxes it absorbed."""
    kept: list[dict[str, Any]] = []
    for detection in sorted(detections, key=lambda d: -d["detection_confidence"]):
        owner = next(
            (
                k
                for k in kept
                if _iou(k["bbox_xyxy"], detection["bbox_xyxy"]) >= iou_threshold
            ),
            None,
        )
        if owner is None:
            kept.append({**detection, "suppressed_classes": []})
        else:
            owner["suppressed_classes"].append(detection["class_name"])
    return kept


def _kept(frame: WindowFrame, config: PlayerTrackingConfig) -> list[dict[str, Any]]:
    return suppress_duplicates(
        [
            d
            for d in frame.detections
            if d["class_name"] in config.detections.classes
            and d["detection_confidence"] >= config.detections.min_confidence
        ],
        config.detections.nms_iou,
    )


def _point(frame: WindowFrame, detection: dict[str, Any]) -> dict[str, Any]:
    return {
        "decode_index": frame.decode_index,
        "source_time_sec": frame.source_time_sec,
        "box": [int(v) for v in detection["bbox_xyxy"]],
        "class_name": detection["class_name"],
        "detection_confidence": detection["detection_confidence"],
        "suppressed_classes": detection["suppressed_classes"],
    }


def track_window(
    frames: list[WindowFrame], event_id: str, config: PlayerTrackingConfig
) -> list[Track]:
    """Track one window's frames (time order) with the configured method."""
    ordered = sorted(frames, key=lambda f: f.source_time_sec)
    if config.method == "appearance":
        kept = [_kept(frame, config) for frame in ordered]
        tracks = run_appearance_tracker(
            kept, [f.camera_offset_px for f in ordered], config.appearance
        )
        return [
            Track(
                number,
                event_id,
                [_point(ordered[f], kept[f][d]) for f, d in sorted(pairs)],
            )
            for number, pairs in enumerate(tracks, start=1)
        ]
    return _track_window_bytetrack(ordered, event_id, config)


def _track_window_bytetrack(
    frames: list[WindowFrame], event_id: str, config: PlayerTrackingConfig
) -> list[Track]:
    """ByteTrack (`trackers`) over one window's frames; local track IDs."""
    import supervision as sv

    tracker = new_bytetrack(config.bytetrack)
    tracks: dict[int, Track] = {}
    for frame in frames:
        kept = _kept(frame, config)
        ox, oy = frame.camera_offset_px
        if kept:
            boxes = np.array([d["bbox_xyxy"] for d in kept], dtype=np.float32)
            boxes -= np.array([ox, oy, ox, oy], dtype=np.float32)
            detections = sv.Detections(
                xyxy=boxes,
                confidence=np.array(
                    [d["detection_confidence"] for d in kept], dtype=np.float32
                ),
                class_id=np.zeros(len(kept), dtype=int),
                data={"index": np.arange(len(kept))},
            )
        else:
            detections = sv.Detections.empty()
            detections.data["index"] = np.array([], dtype=int)
        result = tracker.update(detections)
        for index, local_id in zip(
            result.data.get("index", []), result.tracker_id, strict=True
        ):
            if local_id < 0:  # not (yet) part of a confirmed track
                continue
            detection = kept[int(index)]
            track = tracks.setdefault(int(local_id), Track(int(local_id), event_id))
            track.points.append(_point(frame, detection))
    return [tracks[key] for key in sorted(tracks)]


def _iou(a: list[int], b: list[int]) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union


def max_jump(
    points: list[dict[str, Any]], offsets: dict[int, tuple[float, float]]
) -> tuple[float, float | None]:
    """Largest compensated centre jump in box heights, and when it happened."""
    best, when = 0.0, None
    previous = None
    for point in points:
        ox, oy = offsets[point["decode_index"]]
        x1, y1, x2, y2 = point["box"]
        centre, height = ((x1 + x2) / 2 - ox, (y1 + y2) / 2 - oy), y2 - y1
        if previous is not None:
            (px, py), previous_height = previous
            distance = ((centre[0] - px) ** 2 + (centre[1] - py) ** 2) ** 0.5
            ratio = distance / max(height, previous_height, 1)
            if ratio > best:
                best, when = ratio, point["source_time_sec"]
        previous = (centre, height)
    return best, when


def track_record(
    track: Track,
    frame_positions: dict[int, int],
    offsets: dict[int, tuple[float, float]],
) -> dict[str, Any]:
    """Serializable track with label-free descriptors."""
    positions = [frame_positions[p["decode_index"]] for p in track.points]
    gaps = [b - a - 1 for a, b in pairwise(positions)]
    jump, jump_sec = max_jump(track.points, offsets)
    votes = Counter(
        name
        for p in track.points
        for name in [p["class_name"], *p["suppressed_classes"]]
    )
    referee = votes.get("referee", 0)
    return {
        "track_id": track.track_id,
        "event_id": track.event_id,
        "start_sec": track.points[0]["source_time_sec"],
        "end_sec": track.points[-1]["source_time_sec"],
        "duration_sec": track.points[-1]["source_time_sec"]
        - track.points[0]["source_time_sec"],
        "observations": len(track.points),
        "frames_spanned": positions[-1] - positions[0] + 1,
        "missing_frames": sum(gaps),
        "longest_gap_frames": max(gaps, default=0),
        "class_votes": dict(sorted(votes.items())),
        "majority_class": "referee"
        if referee > sum(votes.values()) - referee
        else "player",
        "max_jump_box_heights": round(jump, 3),
        "max_jump_sec": jump_sec,
        "mean_confidence": float(
            np.mean([p["detection_confidence"] for p in track.points])
        ),
        "points": track.points,
    }


def summarize_window(
    window: dict[str, Any],
    frames: list[WindowFrame],
    tracks: list[dict[str, Any]],
    reliable: list[bool],
    config: PlayerTrackingConfig,
) -> dict[str, Any]:
    """Label-free statistics of one window's tracks."""
    analysis = config.analysis
    start, end = frames[0].source_time_sec, frames[-1].source_time_sec
    by_frame: dict[int, list[tuple[int, list[int]]]] = {}
    for track in tracks:
        for point in track["points"]:
            by_frame.setdefault(point["decode_index"], []).append(
                (track["track_id"], point["box"])
            )
    duplicate_frames, duplicate_pairs = 0, set()
    for items in by_frame.values():
        found = False
        for i, (id_a, box_a) in enumerate(items):
            for id_b, box_b in items[i + 1 :]:
                if _iou(box_a, box_b) >= analysis.duplicate_iou:
                    duplicate_pairs.add(tuple(sorted((id_a, id_b))))
                    found = True
        duplicate_frames += found
    threshold = config.activation_threshold
    confident = sum(
        1
        for f in frames
        for d in suppress_duplicates(
            [
                d
                for d in f.detections
                if d["class_name"] in config.detections.classes
                and d["detection_confidence"] >= config.detections.min_confidence
            ],
            config.detections.nms_iou,
        )
        if d["detection_confidence"] >= threshold
    )
    tracked_confident = sum(
        1 for t in tracks for p in t["points"] if p["detection_confidence"] >= threshold
    )
    players = [t for t in tracks if t["majority_class"] == "player"]
    return {
        **window,
        "frames": len(frames),
        "camera_unreliable_frames": sum(not ok for ok in reliable),
        "tracks": len(tracks),
        "player_tracks": len(players),
        "referee_tracks": len(tracks) - len(players),
        "short_tracks": sum(
            t["duration_sec"] < analysis.short_track_sec for t in tracks
        ),
        "tracks_covering_whole_window": sum(
            t["start_sec"] <= start + analysis.edge_sec
            and t["end_sec"] >= end - analysis.edge_sec
            for t in tracks
        ),
        "starts_inside_window": sum(
            t["start_sec"] > start + analysis.edge_sec for t in tracks
        ),
        "ends_inside_window": sum(
            t["end_sec"] < end - analysis.edge_sec for t in tracks
        ),
        "mixed_class_tracks": sum(
            "referee" in t["class_votes"] and len(t["class_votes"]) > 1 for t in tracks
        ),
        "track_duration_sec": quantiles([t["duration_sec"] for t in tracks]),
        "tracks_per_frame": quantiles(
            [float(len(by_frame.get(f.decode_index, []))) for f in frames]
        ),
        "confident_boxes": confident,
        "confident_boxes_in_tracks": tracked_confident,
        "possible_id_switches": [
            t["track_id"]
            for t in tracks
            if t["max_jump_box_heights"] > analysis.jump_flag_box_heights
        ],
        "duplicate_frames": duplicate_frames,
        "duplicate_track_pairs": sorted(list(pair) for pair in duplicate_pairs),
    }


def crop_label_check(
    tracks: list[dict[str, Any]],
    crops: list[dict[str, Any]],
    team_labels: set[str],
    min_iou: float = 0.7,
) -> dict[str, Any]:
    """Compare tracks with human crop labels (TASK 025 ground truth).

    A reviewed crop is attached to the track point of the same frame whose
    box overlaps it (IoU >= ``min_iou``). A track holding crops of two
    different teams certainly switched identity across teams; same-team
    switches are invisible to this check.
    """
    by_frame: dict[int, list[tuple[int, list[int]]]] = {}
    for track in tracks:
        for point in track["points"]:
            by_frame.setdefault(point["decode_index"], []).append(
                (track["track_id"], point["box"])
            )
    labels: dict[int, list[str]] = {}
    matched = 0
    for crop in crops:
        best = max(
            (
                (_iou(list(crop["box_xyxy"]), box), track_id)
                for track_id, box in by_frame.get(crop["decode_index"], [])
            ),
            default=(0.0, None),
        )
        if best[1] is not None and best[0] >= min_iou:
            matched += 1
            labels.setdefault(best[1], []).append(crop["label"])
    conflicts = sorted(
        track_id
        for track_id, values in labels.items()
        if len(set(values) & team_labels) > 1
    )
    return {
        "crops": len(crops),
        "crops_matched_to_a_track": matched,
        "tracks_with_two_or_more_team_crops": sum(
            sum(v in team_labels for v in values) >= 2 for values in labels.values()
        ),
        "tracks_with_both_teams": conflicts,
        "labels_by_track": {str(k): v for k, v in sorted(labels.items())},
    }
