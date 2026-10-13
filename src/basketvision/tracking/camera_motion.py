"""Global frame-to-frame camera translation by phase correlation (TASK 012).

The game camera mostly pans. The translation of the whole game picture between
consecutive frames is estimated with ``cv2.phaseCorrelate`` on a downscaled
grayscale picture. The low ``response`` (peak strength) values flag frames where
the estimate is unreliable (cuts, heavy blur, zoom). Zoom is not modelled.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from basketvision.models.base import Roi


@dataclass(frozen=True)
class CameraShift:
    """Content displacement (source px) from the previous frame to this one."""

    dx_px: float
    dy_px: float
    response: float


class CameraMotionEstimator:
    def __init__(self, content_roi: Roi, downscale: int) -> None:
        if downscale < 1:
            raise ValueError("downscale must be at least 1")
        self.roi = content_roi
        self.downscale = downscale
        self._previous: np.ndarray | None = None
        self._window: np.ndarray | None = None

    def _prepare(self, rgb: np.ndarray) -> np.ndarray:
        roi, ds = self.roi, self.downscale
        crop = np.ascontiguousarray(rgb[roi.y1 : roi.y2, roi.x1 : roi.x2])
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        size = (gray.shape[1] // ds, gray.shape[0] // ds)
        return cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32)

    def update(self, rgb: np.ndarray) -> CameraShift | None:
        """Shift since the previous frame given to ``update``; None for the first."""
        current = self._prepare(rgb)
        previous, self._previous = self._previous, current
        if previous is None:
            return None
        if self._window is None:
            height, width = current.shape
            self._window = cv2.createHanningWindow((width, height), cv2.CV_32F)
        (dx, dy), response = cv2.phaseCorrelate(previous, current, self._window)
        ds = self.downscale
        return CameraShift(float(dx) * ds, float(dy) * ds, float(response))
