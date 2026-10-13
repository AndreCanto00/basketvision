"""Configuration of the TASK 012 ball detection pass and tracker."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, ValidationError

from basketvision.config import ConfigError, StrictConfig
from basketvision.models.base import Roi

DEFAULT_BALL_TRACKING_CONFIG = Path("configs/ball_tracking.yaml")


class BallDetectionConfig(StrictConfig):
    models_config: Path
    model: str | None = None
    content_roi: Roi
    camera_downscale: int = Field(ge=1, le=16)


class BallTrackerConfig(StrictConfig):
    ball_class: str = Field(min_length=1)
    min_confidence: float = Field(ge=0, lt=1)
    confident_confidence: float = Field(gt=0, lt=1)
    weak_max_gap_sec: float = Field(ge=0)
    camera_compensation: bool
    camera_min_response: float = Field(ge=0, le=1)
    gate_px: float = Field(gt=0)
    gate_growth_px_per_sec: float = Field(ge=0)
    max_speed_px_per_sec: float = Field(gt=0)
    max_gap_sec: float = Field(gt=0)
    max_interpolation_gap_sec: float = Field(ge=0)
    min_track_observations: int = Field(ge=1)
    static_max_p90_speed_px_per_sec: float = Field(ge=0)
    overlay_video_width_px: int = Field(gt=0)


class BallTrackingConfig(StrictConfig):
    schema_version: Literal["1.0"]
    detection: BallDetectionConfig
    tracking: BallTrackerConfig


def load_ball_tracking_config(path: str | Path) -> BallTrackingConfig:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return BallTrackingConfig.model_validate(payload)
    except OSError as exc:
        raise ConfigError(f"Unable to read '{config_path}': {exc}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(
            f"Invalid ball tracking config '{config_path}': {exc}"
        ) from exc
