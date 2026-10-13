"""Adapter for Roboflow model packages run locally with ``inference-models``.

The package directory (``weights.pth`` plus ``model_config.json``,
``class_names.txt``, ``inference_config.json``, ``model_type.json``) lives in
the verified project cache next to the pinned ``weights.pth``; it is loaded
from that directory, offline, without an API key. Acquiring a package needs
the Roboflow API and is a manual, recorded step (D029).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from basketvision.config import Device, ModelEntry
from basketvision.models.base import (
    DetectorAdapter,
    DetectorError,
    ModelMetadata,
    RawDetection,
)

logger = logging.getLogger(__name__)

REQUIRED_FILES = ("model_config.json", "class_names.txt", "inference_config.json")


def _load(package_dir: Path, device: str) -> Any:
    import torch
    from inference_models import AutoModel

    return AutoModel.from_pretrained(str(package_dir), device=torch.device(device))


class RoboflowInferenceAdapter(DetectorAdapter):
    def __init__(self, model: Any, metadata: ModelMetadata) -> None:
        super().__init__(metadata)
        self._model = model
        self._names: list[str] = list(model.class_names)
        unknown = [c for c in metadata.classes if c not in self._names]
        if unknown:
            raise DetectorError(
                f"Configured classes {unknown} are not in the model "
                f"(model classes: {self._names})."
            )

    def _predict_raw(self, frame: np.ndarray) -> list[RawDetection]:
        image_size = None
        if self.metadata.input_shape is not None:
            height, width = self.metadata.input_shape
            image_size = (width, height)
        (detections,) = self._model(
            frame,
            input_color_format="rgb",
            confidence=self.metadata.min_detection_confidence,
            image_size=image_size,
        )
        raw: list[RawDetection] = []
        for box, class_id, confidence in zip(
            detections.xyxy.tolist(),
            detections.class_id.tolist(),
            detections.confidence.tolist(),
            strict=True,
        ):
            name = self._names[int(class_id)]
            if name not in self.metadata.classes:
                continue
            x1, y1, x2, y2 = box
            raw.append(
                RawDetection(
                    class_id=int(class_id),
                    class_name=name,
                    confidence=float(confidence),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        return raw


def build_roboflow_inference_adapter(
    weights: Path, metadata: ModelMetadata, entry: ModelEntry
) -> RoboflowInferenceAdapter:
    package_dir = weights.parent
    missing = [f for f in REQUIRED_FILES if not (package_dir / f).is_file()]
    if missing:
        raise DetectorError(
            f"Roboflow package '{package_dir}' is incomplete (missing {missing})."
        )
    try:
        model = _load(package_dir, metadata.device)
    except Exception as exc:
        if metadata.device != Device.CPU.value:
            logger.warning(
                "Loading on %s failed (%s); falling back to CPU.", metadata.device, exc
            )
            metadata = metadata.model_copy(update={"device": Device.CPU.value})
            model = _load(package_dir, metadata.device)
        else:
            raise DetectorError(f"Unable to load '{package_dir}': {exc}") from exc
    return RoboflowInferenceAdapter(model, metadata)
