"""Player and jersey-number feasibility probe (TASK 024): pure parts.

Configuration, frame selection (1 fps over the whole video plus every frame of
the annotated shot windows) and label-free statistics over the detections:
players per frame, box sizes, number boxes and whether they fall inside a
player box. Nothing here is precision or recall.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, ValidationError, model_validator

from basketvision.annotation.schema import GroundTruthManifest
from basketvision.config import ConfigError, StrictConfig
from basketvision.models.base import Roi
from basketvision.video.sampling import FramePoint, select_frame_points

WHOLE_VIDEO = "whole_video_1fps"
SHOT_WINDOWS = "shot_windows"
ALL_FRAMES = "all_frames"
PLAYER_PREFIX = "player"
NUMBER_CLASS = "number"
REFEREE_CLASS = "referee"


class ProbeDetectionConfig(StrictConfig):
    models_config: Path
    model: str | None = None
    classes: list[str] = Field(min_length=1)
    min_detection_confidence: float = Field(gt=0, lt=1)
    content_roi: Roi


class ProbeSamplingConfig(StrictConfig):
    whole_video_every_sec: float = Field(gt=0)
    ground_truth: Path
    shot_window_pre_release_sec: float = Field(ge=0)
    shot_window_post_anchor_sec: float = Field(ge=0)
    # Also detect every other frame of the video (TASK 027, D038); those
    # frames carry only the "all_frames" set.
    all_frames: bool = False


class ProbeAnalysisConfig(StrictConfig):
    confidence_bands: list[float] = Field(min_length=1)
    count_confidence: float = Field(gt=0, lt=1)
    number_in_player_min_ios: float = Field(gt=0, le=1)
    number_height_thresholds_px: list[int] = Field(min_length=1)

    @model_validator(mode="after")
    def ordered(self) -> ProbeAnalysisConfig:
        if self.confidence_bands != sorted(set(self.confidence_bands)):
            raise ValueError("confidence_bands must be strictly increasing")
        return self


class ProbeSheetsConfig(StrictConfig):
    player_crops: int = Field(ge=1)
    number_crops: int = Field(ge=1)
    numbers_per_shot: int = Field(ge=1)
    player_tile_height_px: int = Field(ge=32)
    number_tile_height_px: int = Field(ge=16)


class PlayerProbeConfig(StrictConfig):
    schema_version: Literal["1.0"]
    detection: ProbeDetectionConfig
    sampling: ProbeSamplingConfig
    analysis: ProbeAnalysisConfig
    contact_sheets: ProbeSheetsConfig

    @model_validator(mode="after")
    def floor_below_counts(self) -> PlayerProbeConfig:
        floor = self.detection.min_detection_confidence
        if self.analysis.count_confidence < floor:
            raise ValueError("count_confidence must not be below the detection floor")
        if self.analysis.confidence_bands[0] < floor:
            raise ValueError("confidence bands must start at or above the floor")
        if NUMBER_CLASS not in self.detection.classes:
            raise ValueError("the probe needs the 'number' class")
        return self


def load_player_probe_config(path: str | Path) -> PlayerProbeConfig:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return PlayerProbeConfig.model_validate(payload)
    except OSError as exc:
        raise ConfigError(f"Unable to read '{config_path}': {exc}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(
            f"Invalid player probe config '{config_path}': {exc}"
        ) from exc


# --- frame selection -----------------------------------------------------------


@dataclass(frozen=True)
class ShotWindow:
    event_id: str
    label: str
    start_sec: float
    end_sec: float
    anchor_sec: float
    shot_release_sec: float | None


@dataclass
class ProbeFrame:
    point: FramePoint
    sets: list[str] = field(default_factory=list)
    shot_event_id: str | None = None


def shot_windows(
    ground_truth: GroundTruthManifest,
    *,
    pre_release_sec: float,
    post_anchor_sec: float,
    duration_sec: float,
) -> list[ShotWindow]:
    """One window per annotated shot, from before the release to past the rim."""
    windows = []
    for item in sorted(ground_truth.annotations, key=lambda a: a.anchor_sec):
        start_reference = (
            item.shot_release_sec
            if item.shot_release_sec is not None
            else item.anchor_sec
        )
        windows.append(
            ShotWindow(
                event_id=item.event_id,
                label=item.label.value,
                start_sec=round(max(0.0, start_reference - pre_release_sec), 3),
                end_sec=round(min(duration_sec, item.anchor_sec + post_anchor_sec), 3),
                anchor_sec=item.anchor_sec,
                shot_release_sec=item.shot_release_sec,
            )
        )
    return windows


def select_probe_frames(
    timeline: list[FramePoint],
    *,
    duration_sec: float,
    every_sec: float,
    windows: list[ShotWindow],
    all_frames: bool = False,
) -> list[ProbeFrame]:
    """Union of the 1 fps sample and every frame inside a shot window (and,
    with ``all_frames``, every frame of the video, each in the ALL_FRAMES set)."""
    frames: dict[int, ProbeFrame] = {}
    if all_frames:
        for point in timeline:
            if point.source_time_sec < duration_sec:
                frames[point.decode_index] = ProbeFrame(point, [ALL_FRAMES])
    for _, point in select_frame_points(
        timeline, duration_sec=duration_sec, every_sec=every_sec
    ):
        frames.setdefault(point.decode_index, ProbeFrame(point)).sets.append(
            WHOLE_VIDEO
        )
    for window in windows:
        for point in timeline:
            if window.start_sec <= point.source_time_sec <= window.end_sec:
                frame = frames.setdefault(point.decode_index, ProbeFrame(point))
                if SHOT_WINDOWS not in frame.sets:
                    frame.sets.append(SHOT_WINDOWS)
                    frame.shot_event_id = window.event_id
    return sorted(frames.values(), key=lambda f: f.point.source_time_sec)


# --- statistics ----------------------------------------------------------------


def is_player(class_name: str) -> bool:
    return class_name.startswith(PLAYER_PREFIX)


def box_size(box: list[int] | tuple[int, ...]) -> tuple[int, int]:
    return box[2] - box[0], box[3] - box[1]


def intersection_over_smaller(
    a: list[int] | tuple[int, ...], b: list[int] | tuple[int, ...]
) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    smaller = min(
        (a[2] - a[0]) * (a[3] - a[1]),
        (b[2] - b[0]) * (b[3] - b[1]),
    )
    return width * height / smaller if smaller > 0 else 0.0


def quantiles(values: list[float]) -> dict[str, float] | None:
    """Min, p10, p50, p90 and max by nearest rank; None for no values."""
    if not values:
        return None
    ordered = sorted(values)

    def rank(fraction: float) -> float:
        return ordered[min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))]

    return {
        "min": ordered[0],
        "p10": rank(0.1),
        "p50": rank(0.5),
        "p90": rank(0.9),
        "max": ordered[-1],
    }


def owning_player(
    number: dict[str, Any], players: list[dict[str, Any]], min_ios: float
) -> dict[str, Any] | None:
    """The player box that best contains a number box (IoS >= min_ios)."""
    best, best_ios = None, min_ios
    for player in players:
        ios = intersection_over_smaller(number["bbox_xyxy"], player["bbox_xyxy"])
        if ios >= best_ios:
            best, best_ios = player, ios
    return best


def _band_counts(confidences: list[float], bands: list[float]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for index, low in enumerate(bands):
        high = bands[index + 1] if index + 1 < len(bands) else None
        key = f"{low:g}-{high:g}" if high is not None else f">={low:g}"
        counts[key] = sum(
            1 for c in confidences if c >= low and (high is None or c < high)
        )
    return counts


def summarize(
    records: list[dict[str, Any]], config: ProbeAnalysisConfig
) -> dict[str, Any]:
    """Label-free statistics over frame records (``detections`` per frame)."""
    floor = config.count_confidence
    classes = sorted({d["class_name"] for r in records for d in r["detections"]})
    per_class: dict[str, Any] = {}
    for name in classes:
        boxes = [d for r in records for d in r["detections"] if d["class_name"] == name]
        counted = [d for d in boxes if d["detection_confidence"] >= floor]
        per_class[name] = {
            "detections_above_floor": len(boxes),
            "detections_counted": len(counted),
            "frames_with_counted": sum(
                1
                for r in records
                if any(
                    d["class_name"] == name and d["detection_confidence"] >= floor
                    for d in r["detections"]
                )
            ),
            "confidence_bands": _band_counts(
                [d["detection_confidence"] for d in boxes], config.confidence_bands
            ),
            "confidence": quantiles([d["detection_confidence"] for d in boxes]),
            "height_px_counted": quantiles(
                [box_size(d["bbox_xyxy"])[1] for d in counted]
            ),
            "width_px_counted": quantiles(
                [box_size(d["bbox_xyxy"])[0] for d in counted]
            ),
        }

    players_per_frame, referees_per_frame = [], []
    numbers, numbers_in_player = [], 0
    players_total, players_with_number = 0, 0
    for record in records:
        counted = [
            d for d in record["detections"] if d["detection_confidence"] >= floor
        ]
        players = [d for d in counted if is_player(d["class_name"])]
        players_per_frame.append(len(players))
        referees_per_frame.append(
            sum(1 for d in counted if d["class_name"] == REFEREE_CLASS)
        )
        owners: set[int] = set()
        for number in (d for d in counted if d["class_name"] == NUMBER_CLASS):
            numbers.append(number)
            owner = owning_player(number, players, config.number_in_player_min_ios)
            if owner is not None:
                numbers_in_player += 1
                owners.add(id(owner))
        players_total += len(players)
        players_with_number += len(owners)

    heights = [box_size(n["bbox_xyxy"])[1] for n in numbers]
    return {
        "frames": len(records),
        "count_confidence": floor,
        "per_class": per_class,
        "players_per_frame": {
            "quantiles": quantiles(players_per_frame),
            "histogram": dict(sorted(Counter(players_per_frame).items())),
        },
        "referees_per_frame": {
            "quantiles": quantiles(referees_per_frame),
            "histogram": dict(sorted(Counter(referees_per_frame).items())),
        },
        "numbers": {
            "counted": len(numbers),
            "frames_with_number": sum(
                1
                for r in records
                if any(
                    d["class_name"] == NUMBER_CLASS
                    and d["detection_confidence"] >= floor
                    for d in r["detections"]
                )
            ),
            "height_px": quantiles(heights),
            "width_px": quantiles([box_size(n["bbox_xyxy"])[0] for n in numbers]),
            "share_at_least_height_px": {
                str(t): (
                    None if not heights else sum(h >= t for h in heights) / len(heights)
                )
                for t in config.number_height_thresholds_px
            },
            "inside_a_player_box": numbers_in_player,
            "inside_a_player_box_share": (
                None if not numbers else numbers_in_player / len(numbers)
            ),
            "players_with_a_number": players_with_number,
            "players_with_a_number_share": (
                None if not players_total else players_with_number / players_total
            ),
        },
    }
