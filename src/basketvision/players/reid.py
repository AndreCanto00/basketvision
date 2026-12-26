"""Player appearance embeddings (ReID) for the identity tracker (D045).

The jersey colour separates the two teams but not teammates; a ReID encoder
separates teammates better over a few seconds, and teams worse (TASK 032).
The tracker therefore uses both: two boxes whose colours differ too much are
never linked, and among the others the ReID distance is the appearance cost.

The encoder is the ``reid`` package's OSNet, loaded from the verified project
cache; nothing is downloaded here. Heavy imports stay lazy.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
from pydantic import Field

from basketvision.config import StrictConfig, load_models_config
from basketvision.players.appearance import appearance_distance


class ReidConfig(StrictConfig):
    models_config: str = Field(min_length=1)
    encoder: str = Field(min_length=1)  # key in the `encoders` of models_config
    # Largest 0.5 * (1 - cosine similarity) that can link a box to a track.
    max_distance: float = Field(gt=0, le=1)


class Encoder(Protocol):
    def embed(self, frame: np.ndarray, boxes: list[list[int]]) -> np.ndarray:
        """L2-normalized embeddings, one row per box of an RGB frame."""
        ...


class ReidEncoder:
    def __init__(self, model: Any) -> None:
        self._model = model

    def embed(self, frame: np.ndarray, boxes: list[list[int]]) -> np.ndarray:
        import supervision as sv

        # The package expects OpenCV's BGR order; decoded frames are RGB.
        bgr = np.ascontiguousarray(frame[:, :, ::-1])
        detections = sv.Detections(xyxy=np.array(boxes, dtype=np.float32))
        rows = self._model.extract_embeddings(detections, bgr, batch_size=64)
        return rows / (np.linalg.norm(rows, axis=1, keepdims=True) + 1e-9)


def make_encoder(config: ReidConfig) -> Encoder:
    from basketvision.models.cache import verify_weights
    from basketvision.models.registry import resolve_device

    models = load_models_config(config.models_config)
    entry = models.encoder(config.encoder)
    weights = verify_weights(models.cache_dir, config.encoder, entry)
    device = resolve_device(entry.device_priority)

    from reid import ReIDModel

    return ReidEncoder(
        ReIDModel.from_pretrained(
            str(weights), architecture=entry.variant, device=device.value
        )
    )


def reid_distance(a: np.ndarray, b: np.ndarray) -> float:
    """0 for the same direction, 1 for the opposite one."""
    norm = max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-9)
    return float(0.5 * (1 - (a @ b) / norm))


def join_appearance(
    histogram: np.ndarray | None, embedding: np.ndarray, colour_bins: int
) -> np.ndarray:
    """One vector per box, so that the tracker averages both cues together.
    A box without a histogram gets zeros, which no colour gate compares."""
    colour = np.zeros(colour_bins) if histogram is None else histogram
    # OpenCV compares float32 histograms only.
    return np.concatenate([colour, embedding]).astype(np.float32)


def gated_distance(
    a: np.ndarray,
    b: np.ndarray,
    colour_bins: int,
    max_colour_distance: float,
    max_reid_distance: float,
) -> float | None:
    """ReID distance of two joined vectors, or None when they cannot match."""
    colour_a, colour_b = a[:colour_bins], b[:colour_bins]
    if (
        colour_a.any()
        and colour_b.any()
        and appearance_distance(colour_a, colour_b) > max_colour_distance
    ):
        return None
    distance = reid_distance(a[colour_bins:], b[colour_bins:])
    return None if distance > max_reid_distance else distance
