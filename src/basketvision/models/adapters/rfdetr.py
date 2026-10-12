"""RF-DETR detection adapter (official `rfdetr` package, COCO checkpoints).

The checkpoint path handed to `rfdetr` always comes from the verified cache.
Its filename is deliberately not one of rfdetr's registered asset names, so the
library finds an existing file and never triggers its own download.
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

# Only Apache-2.0 detection variants; XL/2XL are PML-1.0 and stay excluded.
APACHE_VARIANTS = frozenset(
    {"RFDETRNano", "RFDETRSmall", "RFDETRMedium", "RFDETRLarge"}
)
_REGISTERED_ASSET_NAMES = frozenset(
    {"rf-detr-nano.pth", "rf-detr-small.pth", "rf-detr-medium.pth", "rf-detr-large.pth"}
)


def _construct(variant: str, weights: Path, device: str) -> Any:
    import rfdetr

    model_class = getattr(rfdetr, variant, None)
    if model_class is None:
        raise DetectorError(f"rfdetr does not provide variant '{variant}'.")
    return model_class(pretrain_weights=str(weights.resolve()), device=device)


class RFDETRAdapter(DetectorAdapter):
    def __init__(self, model: Any, metadata: ModelMetadata) -> None:
        super().__init__(metadata)
        self._model = model
        from rfdetr.assets.coco_classes import COCO_CLASSES

        self._coco_classes: dict[int, str] = dict(COCO_CLASSES)

    def _predict_raw(self, frame: np.ndarray) -> list[RawDetection]:
        result = self._model.predict(
            frame,
            threshold=self.metadata.min_detection_confidence,
            shape=self.metadata.input_shape,
            include_source_image=False,
        )
        names = result.data.get("class_name") if result.data else None
        raw: list[RawDetection] = []
        for index in range(len(result)):
            class_id = int(result.class_id[index])
            class_name = (
                str(names[index])
                if names is not None
                else self._coco_classes.get(class_id, str(class_id))
            )
            x1, y1, x2, y2 = (float(value) for value in result.xyxy[index])
            raw.append(
                RawDetection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=float(result.confidence[index]),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        return raw


def _warm_up(adapter: RFDETRAdapter) -> None:
    adapter.predict(np.zeros((64, 64, 3), dtype=np.uint8))


def build_rfdetr_adapter(
    weights: Path, metadata: ModelMetadata, entry: ModelEntry
) -> DetectorAdapter:
    if entry.variant not in APACHE_VARIANTS:
        raise DetectorError(
            f"RF-DETR variant '{entry.variant}' is not an approved Apache-2.0 "
            f"detection variant ({', '.join(sorted(APACHE_VARIANTS))})."
        )
    if weights.name in _REGISTERED_ASSET_NAMES:
        raise DetectorError(
            f"Cached weights must not use rfdetr's registered name '{weights.name}', "
            "which would let the library manage downloads itself."
        )
    try:
        adapter = RFDETRAdapter(
            _construct(entry.variant, weights, metadata.device), metadata
        )
        _warm_up(adapter)
        return adapter
    except (RuntimeError, NotImplementedError) as exc:
        if metadata.device != Device.MPS.value:
            raise DetectorError(f"Unable to run {entry.variant}: {exc}") from exc
        logger.warning(
            "MPS failed for %s (%s); falling back to CPU.", entry.variant, exc
        )
    cpu_metadata = metadata.model_copy(update={"device": Device.CPU.value})
    adapter = RFDETRAdapter(_construct(entry.variant, weights, "cpu"), cpu_metadata)
    _warm_up(adapter)
    return adapter
