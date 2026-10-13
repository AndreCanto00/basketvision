"""Jersey appearance features for player tracking (TASK 026).

A detection's appearance is a normalized HSV colour histogram of its torso
(a fixed sub-box of the player box, where the jersey is), from source pixels.
Two appearances are compared with the Bhattacharyya distance in [0, 1]
(0 = identical colour distributions). No model and no training.
"""

from __future__ import annotations

import cv2
import numpy as np

from basketvision.config import StrictConfig


class TorsoRegion(StrictConfig):
    """Torso as fractions of the box width and height."""

    x0: float = 0.2
    x1: float = 0.8
    y0: float = 0.15
    y1: float = 0.55


def torso_histogram(
    frame: np.ndarray,
    box: list[int] | tuple[int, ...],
    torso: TorsoRegion,
    bins: tuple[int, int, int],
) -> np.ndarray | None:
    """L1-normalized HSV histogram of the torso of an RGB frame box, or None."""
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    tx1 = int(x1 + torso.x0 * width)
    tx2 = int(x1 + torso.x1 * width)
    ty1 = int(y1 + torso.y0 * height)
    ty2 = int(y1 + torso.y1 * height)
    frame_h, frame_w = frame.shape[:2]
    tx1, tx2 = max(0, tx1), min(frame_w, tx2)
    ty1, ty2 = max(0, ty1), min(frame_h, ty2)
    if tx2 - tx1 < 2 or ty2 - ty1 < 2:
        return None
    hsv = cv2.cvtColor(np.ascontiguousarray(frame[ty1:ty2, tx1:tx2]), cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(bins), [0, 180, 0, 256, 0, 256])
    total = float(hist.sum())
    if total <= 0:
        return None
    return (hist.flatten() / total).astype(np.float32)


def appearance_distance(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Bhattacharyya distance; unknown appearance counts as neutral (0.5)."""
    if a is None or b is None:
        return 0.5
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))
