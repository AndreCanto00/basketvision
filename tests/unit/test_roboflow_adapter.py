from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from basketvision.config import load_models_config
from basketvision.models.adapters import roboflow_inference
from basketvision.models.adapters.roboflow_inference import (
    RoboflowInferenceAdapter,
    build_roboflow_inference_adapter,
)
from basketvision.models.base import DetectorError, ModelMetadata, Roi

NAMES = ["ball", "ball-in-basket", "number", "player", "rim"]


class FakeModel:
    class_names = NAMES

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(self, frame, **kwargs):
        self.calls.append({"shape": frame.shape, **kwargs})
        return [
            SimpleNamespace(
                xyxy=torch.tensor(
                    [[10.0, 20.0, 30.0, 40.0], [50, 5, 90, 25], [0, 0, 8, 8]]
                ),
                class_id=torch.tensor([0, 4, 2]),
                confidence=torch.tensor([0.8, 0.6, 0.9]),
            )
        ]


def _metadata(**overrides) -> ModelMetadata:
    values = {
        "model_key": "bb", "adapter": "roboflow_inference", "variant": "rfdetr-medium",
        "revision": "13", "package": None, "weights_filename": "weights.pth",
        "weights_sha256": "0" * 64, "device": "cpu", "min_detection_confidence": 0.15,
        "classes": ("ball", "rim"),
    }  # fmt: skip
    values.update(overrides)
    return ModelMetadata(**values)


def test_adapter_maps_classes_filters_and_offsets_roi() -> None:
    model = FakeModel()
    adapter = RoboflowInferenceAdapter(model, _metadata())
    frame = np.zeros((200, 300, 3), dtype=np.uint8)

    result = adapter.predict(frame, roi=Roi(x1=100, y1=50, x2=250, y2=150))

    assert [(d.class_name, d.bbox_xyxy) for d in result.detections] == [
        ("ball", (110, 70, 130, 90)),
        ("rim", (150, 55, 190, 75)),
    ]  # "number" is not a configured class
    call = model.calls[0]
    assert call["shape"] == (100, 150, 3)  # the ROI crop
    assert call["input_color_format"] == "rgb" and call["confidence"] == 0.15
    assert call["image_size"] is None


def test_adapter_passes_input_shape_and_rejects_unknown_classes() -> None:
    model = FakeModel()
    adapter = RoboflowInferenceAdapter(model, _metadata(input_shape=(704, 1248)))
    adapter.predict(np.zeros((64, 64, 3), dtype=np.uint8))
    assert model.calls[0]["image_size"] == (1248, 704)  # (width, height)
    with pytest.raises(DetectorError, match="not in the model"):
        RoboflowInferenceAdapter(FakeModel(), _metadata(classes=("ball", "hoop")))


def test_incomplete_package_is_refused(tmp_path: Path) -> None:
    (tmp_path / "weights.pth").write_bytes(b"x")
    with pytest.raises(DetectorError, match="incomplete"):
        build_roboflow_inference_adapter(tmp_path / "weights.pth", _metadata(), None)


def test_cpu_fallback_when_the_device_fails(tmp_path: Path, monkeypatch) -> None:
    for name in ("weights.pth", *roboflow_inference.REQUIRED_FILES):
        (tmp_path / name).write_text("{}")
    devices = []

    def fake_load(package_dir: Path, device: str):
        devices.append(device)
        if device == "mps":
            raise RuntimeError("unsupported op")
        return FakeModel()

    monkeypatch.setattr(roboflow_inference, "_load", fake_load)
    adapter = build_roboflow_inference_adapter(
        tmp_path / "weights.pth", _metadata(device="mps"), None
    )
    assert devices == ["mps", "cpu"] and adapter.metadata.device == "cpu"


def test_repository_entry_is_valid() -> None:
    _, entry = load_models_config("configs/models.yaml").entry("basketball_rfdetr_v13")
    assert (
        entry.adapter == "roboflow_inference" and entry.license.weights == "CC-BY-4.0"
    )
    assert "ball" in entry.inference.classes and "rim" in entry.inference.classes
