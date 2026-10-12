"""Detector adapter contract shared by every model backend.

Boxes use integer pixel ``[x1, y1, x2, y2]`` coordinates with a top-left origin
in the *full source frame*, even when inference ran on an ROI crop.
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from basketvision.errors import BasketVisionError


class DetectorError(BasketVisionError):
    """Raised when a detector cannot be built or cannot process a frame."""


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)


class Roi(_Frozen):
    """Axis-aligned region of interest in source-frame pixels (x2/y2 exclusive)."""

    x1: int = Field(ge=0)
    y1: int = Field(ge=0)
    x2: int
    y2: int

    @model_validator(mode="after")
    def positive_area(self) -> Roi:
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("ROI must have a positive width and height")
        return self


class Detection(_Frozen):
    class_id: int
    class_name: str
    detection_confidence: float = Field(ge=0, le=1)
    bbox_xyxy: tuple[int, int, int, int]


class PredictionResult(_Frozen):
    frame_width_px: int = Field(gt=0)
    frame_height_px: int = Field(gt=0)
    roi: Roi | None
    latency_ms: float = Field(ge=0)
    detections: tuple[Detection, ...]


class ModelMetadata(_Frozen):
    """Provenance recorded with every prediction run."""

    model_key: str
    adapter: str
    variant: str
    revision: str
    package: str | None
    weights_filename: str
    weights_sha256: str
    device: str
    min_detection_confidence: float
    classes: tuple[str, ...]
    input_shape: tuple[int, int] | None = None
    confident_detection_confidence: float | None = None


class RawDetection(_Frozen):
    """Adapter output in crop-relative float pixels, before clipping and offset."""

    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


def _validate_frame(frame: Any) -> tuple[int, int]:
    if not isinstance(frame, np.ndarray):
        raise DetectorError("Frames must be numpy arrays.")
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise DetectorError(
            "Frames must be RGB uint8 arrays shaped (height, width, 3); "
            f"received shape {frame.shape} and dtype {frame.dtype}."
        )
    height, width = frame.shape[:2]
    if height == 0 or width == 0:
        raise DetectorError("Frames must not be empty.")
    return width, height


def _to_frame_box(
    raw: RawDetection,
    *,
    offset_x: int,
    offset_y: int,
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    x1 = min(max(math.floor(raw.x1) + offset_x, 0), width)
    y1 = min(max(math.floor(raw.y1) + offset_y, 0), height)
    x2 = min(max(math.ceil(raw.x2) + offset_x, 0), width)
    y2 = min(max(math.ceil(raw.y2) + offset_y, 0), height)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


class DetectorAdapter(ABC):
    """Base class: validates frames, applies ROI crops, and measures latency.

    Subclasses implement only :meth:`_predict_raw` and must not perform network
    access or weight downloads; weights arrive through the verified model cache.
    """

    def __init__(self, metadata: ModelMetadata) -> None:
        self.metadata = metadata

    @abstractmethod
    def _predict_raw(self, frame: np.ndarray) -> list[RawDetection]:
        """Run the model on a contiguous RGB uint8 frame or crop."""

    def predict(self, frame: np.ndarray, roi: Roi | None = None) -> PredictionResult:
        width, height = _validate_frame(frame)
        offset_x = offset_y = 0
        model_input = frame
        if roi is not None:
            if roi.x2 > width or roi.y2 > height:
                raise DetectorError(
                    f"ROI {roi.x1, roi.y1, roi.x2, roi.y2} exceeds the "
                    f"{width}x{height} frame."
                )
            offset_x, offset_y = roi.x1, roi.y1
            model_input = np.ascontiguousarray(frame[roi.y1 : roi.y2, roi.x1 : roi.x2])

        started = time.perf_counter()
        raw_detections = self._predict_raw(model_input)
        latency_ms = (time.perf_counter() - started) * 1000

        allowed = set(self.metadata.classes)
        detections: list[Detection] = []
        for raw in raw_detections:
            if raw.class_name not in allowed:
                continue
            if raw.confidence < self.metadata.min_detection_confidence:
                continue
            box = _to_frame_box(
                raw, offset_x=offset_x, offset_y=offset_y, width=width, height=height
            )
            if box is None:
                continue
            detections.append(
                Detection(
                    class_id=raw.class_id,
                    class_name=raw.class_name,
                    detection_confidence=min(max(raw.confidence, 0.0), 1.0),
                    bbox_xyxy=box,
                )
            )
        detections.sort(key=lambda item: -item.detection_confidence)
        return PredictionResult(
            frame_width_px=width,
            frame_height_px=height,
            roi=roi,
            latency_ms=latency_ms,
            detections=tuple(detections),
        )
