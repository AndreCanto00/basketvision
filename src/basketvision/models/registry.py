"""Map configuration entries to detector adapters without eager heavy imports."""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from pathlib import Path

from basketvision.config import Device, ModelEntry, ModelsConfig
from basketvision.models.base import DetectorAdapter, DetectorError, ModelMetadata
from basketvision.models.cache import verify_weights

logger = logging.getLogger(__name__)

AdapterFactory = Callable[[Path, ModelMetadata, ModelEntry], DetectorAdapter]

# Adapter name -> "module:attribute". Modules are imported only when a model of
# that kind is actually built, so `import basketvision` never pulls in torch.
_ADAPTER_PATHS: dict[str, str] = {
    "rfdetr": "basketvision.models.adapters.rfdetr:build_rfdetr_adapter",
    "roboflow_inference": (
        "basketvision.models.adapters.roboflow_inference:"
        "build_roboflow_inference_adapter"
    ),
}
_ADAPTER_OVERRIDES: dict[str, AdapterFactory] = {}


def register_adapter(name: str, factory: AdapterFactory) -> None:
    """Register an in-process adapter factory (used by tests and extensions)."""
    _ADAPTER_OVERRIDES[name] = factory


def unregister_adapter(name: str) -> None:
    _ADAPTER_OVERRIDES.pop(name, None)


def known_adapters() -> list[str]:
    return sorted({*_ADAPTER_PATHS, *_ADAPTER_OVERRIDES})


def _factory(name: str) -> AdapterFactory:
    if name in _ADAPTER_OVERRIDES:
        return _ADAPTER_OVERRIDES[name]
    target = _ADAPTER_PATHS.get(name)
    if target is None:
        raise DetectorError(
            f"Unknown adapter '{name}' (known: {', '.join(known_adapters())})."
        )
    module_name, attribute = target.split(":")
    return getattr(importlib.import_module(module_name), attribute)


def mps_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.backends.mps.is_available())


def resolve_device(
    priority: list[Device],
    *,
    requested: Device | None = None,
    mps_check: Callable[[], bool] = mps_available,
) -> Device:
    """Pick the first usable device; an explicit request must be usable."""
    candidates = [requested] if requested is not None else priority
    for device in candidates:
        if device is Device.CPU:
            return device
        if device is Device.MPS and mps_check():
            return device
    if requested is not None:
        raise DetectorError(f"Requested device '{requested}' is not available.")
    logger.warning("No device in %s is available; using CPU.", priority)
    return Device.CPU


def build_detector(
    config: ModelsConfig,
    model_key: str | None = None,
    *,
    device: Device | None = None,
    input_shape: tuple[int, int] | None = None,
    min_detection_confidence: float | None = None,
    classes: tuple[str, ...] | None = None,
) -> DetectorAdapter:
    """Verify cached weights and construct the configured adapter.

    ``input_shape`` overrides the configured model input size for one build
    (used by benchmark variants) without changing the weights or cache entry;
    ``min_detection_confidence`` and ``classes`` likewise override the recorded
    floor and kept classes (used by the TASK 024 player probe).
    """
    key, entry = config.entry(model_key)
    path = verify_weights(config.cache_dir, key, entry)
    resolved = resolve_device(entry.inference.device_priority, requested=device)
    metadata = ModelMetadata(
        model_key=key,
        adapter=entry.adapter,
        variant=entry.variant,
        revision=entry.revision,
        package=entry.package,
        weights_filename=entry.weights.filename,
        weights_sha256=entry.weights.sha256 or "",
        device=resolved.value,
        min_detection_confidence=(
            min_detection_confidence or entry.inference.min_detection_confidence
        ),
        classes=classes or tuple(entry.inference.classes),
        input_shape=input_shape or entry.inference.input_shape,
        confident_detection_confidence=entry.inference.confident_detection_confidence,
    )
    return _factory(entry.adapter)(path, metadata, entry)
