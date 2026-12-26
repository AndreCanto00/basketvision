from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from basketvision.cli import main
from basketvision.config import ConfigError, Device, ModelEntry, load_models_config
from basketvision.models.base import (
    DetectorAdapter,
    DetectorError,
    ModelMetadata,
    RawDetection,
    Roi,
)
from basketvision.models.cache import (
    PROVENANCE_FILENAME,
    ModelCacheError,
    fetch_weights,
    verify_weights,
    weights_path,
)
from basketvision.models.registry import (
    build_detector,
    register_adapter,
    resolve_device,
    unregister_adapter,
)
from basketvision.models.run import PredictionRunError, predict_frames

WEIGHTS = b"fake-weights" * 1000
WEIGHTS_MD5 = hashlib.md5(WEIGHTS, usedforsecurity=False).hexdigest()
WEIGHTS_SHA256 = hashlib.sha256(WEIGHTS).hexdigest()
REPO_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "models.yaml"


def _entry(**overrides: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "adapter": "fake",
        "variant": "FakeNet",
        "revision": "1.0",
        "package": None,
        "approved": True,
        "approval": {"decision": "D999", "date": "2026-10-12"},
        "license": {
            "code": "Apache-2.0",
            "weights": "Apache-2.0",
            "commercial_use": "permitted",
        },
        "weights": {
            "filename": "fake.pth",
            "url": "https://example.invalid/fake.pth",
            "md5": WEIGHTS_MD5,
            "sha256": WEIGHTS_SHA256,
            "size_bytes": len(WEIGHTS),
        },
        "inference": {
            "device_priority": ["cpu"],
            "min_detection_confidence": 0.3,
            "classes": ["sports ball", "person"],
        },
    }
    entry.update(overrides)
    return entry


def _write_config(tmp_path: Path, models: dict[str, object], active: str) -> Path:
    path = tmp_path / "models.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "active_detector": active,
                "cache_dir": str(tmp_path / "cache"),
                "models": models,
            }
        ),
        encoding="utf-8",
    )
    return path


def _opener(payload: bytes):
    def open_url(url: str) -> io.BytesIO:
        return io.BytesIO(payload)

    return open_url


class FakeAdapter(DetectorAdapter):
    def __init__(self, metadata: ModelMetadata, raw: list[RawDetection]) -> None:
        super().__init__(metadata)
        self.raw = raw
        self.inputs: list[np.ndarray] = []

    def _predict_raw(self, frame: np.ndarray) -> list[RawDetection]:
        self.inputs.append(frame)
        return list(self.raw)


def _metadata(**overrides: object) -> ModelMetadata:
    values: dict[str, object] = {
        "model_key": "fake_model",
        "adapter": "fake",
        "variant": "FakeNet",
        "revision": "1.0",
        "package": None,
        "weights_filename": "fake.pth",
        "weights_sha256": WEIGHTS_SHA256,
        "device": "cpu",
        "min_detection_confidence": 0.3,
        "classes": ("sports ball", "person"),
    }
    values.update(overrides)
    return ModelMetadata(**values)


def _raw(name: str, confidence: float, box: tuple[float, ...]) -> RawDetection:
    x1, y1, x2, y2 = box
    class_id = 37 if name == "sports ball" else 1
    return RawDetection(
        class_id=class_id,
        class_name=name,
        confidence=confidence,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
    )


@pytest.fixture
def fake_adapter_registered():
    built: list[FakeAdapter] = []

    def factory(path: Path, metadata: ModelMetadata, entry: ModelEntry):
        adapter = FakeAdapter(metadata, [_raw("sports ball", 0.9, (1, 1, 5, 5))])
        built.append(adapter)
        return adapter

    register_adapter("fake", factory)
    yield built
    unregister_adapter("fake")


# --- configuration -----------------------------------------------------------


def test_repository_models_config_is_valid() -> None:
    config = load_models_config(REPO_CONFIG)
    active, _ = config.entry()
    _, entry = config.entry("rfdetr_medium_coco")

    assert active == "basketball_rfdetr_v13"  # the pipeline's detector (D030)
    assert entry.variant == "RFDETRMedium"
    assert entry.weights.url.startswith("https://")
    assert entry.license.weights == "Apache-2.0"


def test_config_rejects_unknown_active_detector(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"a": _entry()}, active="missing")

    with pytest.raises(ConfigError, match="active_detector 'missing'"):
        load_models_config(path)


def test_config_fails_fast_on_missing_threshold(tmp_path: Path) -> None:
    entry = _entry()
    entry["inference"] = {"device_priority": ["cpu"], "classes": ["person"]}
    path = _write_config(tmp_path, {"a": entry}, active="a")

    with pytest.raises(ConfigError, match="min_detection_confidence"):
        load_models_config(path)


def test_config_rejects_cuda_and_plain_http(tmp_path: Path) -> None:
    entry = _entry()
    entry["inference"] = {
        "device_priority": ["cuda"],
        "min_detection_confidence": 0.3,
        "classes": ["person"],
    }
    with pytest.raises(ConfigError, match="device_priority"):
        load_models_config(_write_config(tmp_path, {"a": entry}, active="a"))

    insecure = _entry()
    insecure["weights"] = {**insecure["weights"], "url": "http://example.invalid/w"}
    with pytest.raises(ConfigError, match="url"):
        load_models_config(_write_config(tmp_path, {"a": insecure}, active="a"))


def test_config_requires_approval_record_for_approved_models(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"a": _entry(approval=None)}, active="a")

    with pytest.raises(ConfigError, match="approval decision"):
        load_models_config(path)


def test_config_reports_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Unable to read"):
        load_models_config(tmp_path / "absent.yaml")


# --- cache -------------------------------------------------------------------


def test_fetch_verifies_checksums_and_records_provenance(tmp_path: Path) -> None:
    config = load_models_config(_write_config(tmp_path, {"m": _entry()}, "m"))
    key, entry = config.entry()

    path = fetch_weights(
        config.cache_dir, key, entry, accept_license=True, opener=_opener(WEIGHTS)
    )

    assert path.read_bytes() == WEIGHTS
    provenance = json.loads((path.parent / PROVENANCE_FILENAME).read_text())
    assert provenance["sha256"] == WEIGHTS_SHA256
    assert provenance["md5"] == WEIGHTS_MD5
    assert provenance["approval"]["decision"] == "D999"
    assert verify_weights(config.cache_dir, key, entry) == path


def test_fetch_rejects_invalid_checksum_and_leaves_nothing(tmp_path: Path) -> None:
    config = load_models_config(_write_config(tmp_path, {"m": _entry()}, "m"))
    key, entry = config.entry()
    tampered = b"x" + WEIGHTS[1:]

    with pytest.raises(ModelCacheError, match="failed verification: md5"):
        fetch_weights(
            config.cache_dir, key, entry, accept_license=True, opener=_opener(tampered)
        )

    target = weights_path(config.cache_dir, key, entry)
    assert not target.exists()
    assert list(target.parent.iterdir()) == []


def test_fetch_requires_explicit_license_acceptance(tmp_path: Path) -> None:
    config = load_models_config(_write_config(tmp_path, {"m": _entry()}, "m"))
    key, entry = config.entry()

    def forbidden(url: str):
        raise AssertionError("network must not be touched")

    with pytest.raises(ModelCacheError, match="--accept-license"):
        fetch_weights(
            config.cache_dir, key, entry, accept_license=False, opener=forbidden
        )


def test_unapproved_model_can_be_neither_fetched_nor_loaded(tmp_path: Path) -> None:
    config = load_models_config(
        _write_config(tmp_path, {"m": _entry(approved=False, approval=None)}, "m")
    )
    key, entry = config.entry()

    with pytest.raises(ModelCacheError, match="not approved"):
        fetch_weights(
            config.cache_dir, key, entry, accept_license=True, opener=_opener(WEIGHTS)
        )
    with pytest.raises(ModelCacheError, match="not approved"):
        verify_weights(config.cache_dir, key, entry)


def test_verify_detects_tampering_after_download(tmp_path: Path) -> None:
    config = load_models_config(_write_config(tmp_path, {"m": _entry()}, "m"))
    key, entry = config.entry()
    path = fetch_weights(
        config.cache_dir, key, entry, accept_license=True, opener=_opener(WEIGHTS)
    )
    path.write_bytes(b"y" + WEIGHTS[1:])

    with pytest.raises(ModelCacheError, match="SHA-256 verification"):
        verify_weights(config.cache_dir, key, entry)


def test_verify_requires_a_pinned_sha256(tmp_path: Path) -> None:
    entry_values = _entry()
    entry_values["weights"] = {**entry_values["weights"], "sha256": None}
    config = load_models_config(_write_config(tmp_path, {"m": entry_values}, "m"))
    key, entry = config.entry()
    fetch_weights(
        config.cache_dir, key, entry, accept_license=True, opener=_opener(WEIGHTS)
    )

    with pytest.raises(ModelCacheError, match=r"no pinned weights\.sha256"):
        verify_weights(config.cache_dir, key, entry)


def test_fetch_reuses_verified_weights_without_network(tmp_path: Path) -> None:
    config = load_models_config(_write_config(tmp_path, {"m": _entry()}, "m"))
    key, entry = config.entry()
    fetch_weights(
        config.cache_dir, key, entry, accept_license=True, opener=_opener(WEIGHTS)
    )

    def forbidden(url: str):
        raise AssertionError("network must not be touched")

    assert fetch_weights(
        config.cache_dir, key, entry, accept_license=True, opener=forbidden
    ).exists()


# --- adapter contract ----------------------------------------------------------


def test_predict_filters_classes_and_confidence_and_sorts() -> None:
    adapter = FakeAdapter(
        _metadata(),
        [
            _raw("person", 0.5, (0, 0, 10, 10)),
            _raw("sports ball", 0.95, (2, 2, 4, 4)),
            _raw("sports ball", 0.1, (2, 2, 4, 4)),
            _raw("chair", 0.99, (0, 0, 5, 5)),
        ],
    )
    result = adapter.predict(np.zeros((20, 30, 3), dtype=np.uint8))

    assert [d.class_name for d in result.detections] == ["sports ball", "person"]
    assert (result.frame_width_px, result.frame_height_px) == (30, 20)
    assert result.latency_ms >= 0


def test_predict_maps_roi_boxes_back_to_frame_coordinates() -> None:
    adapter = FakeAdapter(_metadata(), [_raw("sports ball", 0.9, (1.2, 2.7, 4.1, 5.0))])
    frame = np.zeros((100, 200, 3), dtype=np.uint8)

    result = adapter.predict(frame, roi=Roi(x1=50, y1=10, x2=90, y2=60))

    assert adapter.inputs[0].shape == (50, 40, 3)
    assert result.detections[0].bbox_xyxy == (51, 12, 55, 15)
    assert result.roi == Roi(x1=50, y1=10, x2=90, y2=60)


def test_predict_clips_boxes_and_drops_degenerate_ones() -> None:
    adapter = FakeAdapter(
        _metadata(),
        [
            _raw("person", 0.9, (-5, -5, 500, 500)),
            _raw("sports ball", 0.9, (300, 300, 310, 310)),
        ],
    )
    result = adapter.predict(np.zeros((40, 60, 3), dtype=np.uint8))

    assert [d.bbox_xyxy for d in result.detections] == [(0, 0, 60, 40)]


def test_predict_rejects_invalid_frames_and_rois() -> None:
    adapter = FakeAdapter(_metadata(), [])

    with pytest.raises(DetectorError, match="RGB uint8"):
        adapter.predict(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(DetectorError, match="RGB uint8"):
        adapter.predict(np.zeros((10, 10, 3), dtype=np.float32))
    with pytest.raises(DetectorError, match="exceeds"):
        adapter.predict(
            np.zeros((10, 10, 3), dtype=np.uint8), roi=Roi(x1=0, y1=0, x2=11, y2=5)
        )
    with pytest.raises(ValueError, match="positive width"):
        Roi(x1=5, y1=0, x2=5, y2=5)


# --- registry and device -------------------------------------------------------


def test_resolve_device_prefers_mps_then_falls_back_to_cpu() -> None:
    priority = [Device.MPS, Device.CPU]

    assert resolve_device(priority, mps_check=lambda: True) is Device.MPS
    assert resolve_device(priority, mps_check=lambda: False) is Device.CPU
    with pytest.raises(DetectorError, match="not available"):
        resolve_device(priority, requested=Device.MPS, mps_check=lambda: False)


def test_switching_active_detector_in_yaml_changes_the_built_model(
    tmp_path: Path, fake_adapter_registered: list[FakeAdapter]
) -> None:
    second = _entry(variant="OtherNet", revision="2.0")
    path = _write_config(tmp_path, {"first": _entry(), "second": second}, "first")
    for key in ("first", "second"):
        config = load_models_config(path)
        _, entry = config.entry(key)
        fetch_weights(
            config.cache_dir, key, entry, accept_license=True, opener=_opener(WEIGHTS)
        )

    first = build_detector(load_models_config(path))
    raw = yaml.safe_load(path.read_text())
    raw["active_detector"] = "second"
    path.write_text(yaml.safe_dump(raw))
    second_detector = build_detector(load_models_config(path))

    assert first.metadata.model_key == "first"
    assert (second_detector.metadata.model_key, second_detector.metadata.variant) == (
        "second",
        "OtherNet",
    )


def test_build_detector_overrides_classes_for_one_build(
    tmp_path: Path, fake_adapter_registered: list[FakeAdapter]
) -> None:
    path = _write_config(tmp_path, {"m": _entry()}, "m")
    config = load_models_config(path)
    _, entry = config.entry("m")
    fetch_weights(
        config.cache_dir, "m", entry, accept_license=True, opener=_opener(WEIGHTS)
    )

    default = build_detector(config)
    probe = build_detector(config, classes=("player", "number"))

    assert default.metadata.classes == tuple(entry.inference.classes)
    assert probe.metadata.classes == ("player", "number")


def test_build_detector_refuses_uncached_weights(
    tmp_path: Path, fake_adapter_registered: list[FakeAdapter]
) -> None:
    config = load_models_config(_write_config(tmp_path, {"m": _entry()}, "m"))

    with pytest.raises(ModelCacheError, match="not cached"):
        build_detector(config)
    assert fake_adapter_registered == []


def test_unknown_adapter_is_rejected(tmp_path: Path) -> None:
    config = load_models_config(
        _write_config(tmp_path, {"m": _entry(adapter="nope")}, "m")
    )
    key, entry = config.entry()
    fetch_weights(
        config.cache_dir, key, entry, accept_license=True, opener=_opener(WEIGHTS)
    )

    with pytest.raises(DetectorError, match="Unknown adapter 'nope'"):
        build_detector(config)


def test_rfdetr_adapter_rejects_pml_variants_and_registered_names(
    tmp_path: Path,
) -> None:
    from basketvision.models.adapters.rfdetr import build_rfdetr_adapter

    entry = ModelEntry.model_validate(_entry(adapter="rfdetr", variant="RFDETRXLarge"))
    with pytest.raises(DetectorError, match=r"not an approved Apache-2\.0"):
        build_rfdetr_adapter(tmp_path / "w.pth", _metadata(), entry)

    entry = ModelEntry.model_validate(_entry(adapter="rfdetr", variant="RFDETRMedium"))
    with pytest.raises(DetectorError, match="registered name"):
        build_rfdetr_adapter(tmp_path / "rf-detr-medium.pth", _metadata(), entry)


def test_importing_the_cli_does_not_load_ml_frameworks() -> None:
    code = (
        "import sys, basketvision.cli, basketvision.models.registry; "
        "print(sorted(m for m in ('torch', 'rfdetr') if m in sys.modules))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert completed.stdout.strip() == "[]"


# --- prediction runs -------------------------------------------------------------


def _frames_manifest(tmp_path: Path) -> Path:
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    frames = []
    for index in range(3):
        name = f"frame_{index:04d}.jpg"
        Image.new("RGB", (32, 24), color=(index * 40, 0, 0)).save(frames_dir / name)
        frames.append(
            {
                "id": f"frame_{index:04d}",
                "path": name,
                "source_time_sec": index * 0.5,
                "pts_time_sec": index * 0.5 + 0.01,
            }
        )
    manifest = frames_dir / "frames_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "source_video": {"id": "abc", "path": "game.mp4"},
                "sampling": {"every_sec": 0.5},
                "frames": frames,
            }
        )
    )
    return manifest


def test_predict_frames_writes_provenance_and_detections(tmp_path: Path) -> None:
    adapter = FakeAdapter(_metadata(), [_raw("sports ball", 0.8, (1, 1, 6, 6))])
    output = predict_frames(adapter, _frames_manifest(tmp_path), tmp_path / "run")

    payload = json.loads(output.read_text())
    assert payload["model"]["weights_sha256"] == WEIGHTS_SHA256
    assert payload["thresholds"] == {
        "min_detection_confidence": 0.3,
        "confident_detection_confidence": None,
        "score_is_calibrated_probability": False,
    }
    assert [f["source_time_sec"] for f in payload["frames"]] == [0.0, 0.5, 1.0]
    assert payload["frames"][0]["detections"][0]["bbox_xyxy"] == [1, 1, 6, 6]
    assert payload["summary"]["per_class"]["sports ball"]["frames_with_detection"] == 3
    assert payload["summary"]["per_class"]["person"]["max_confidence"] is None
    assert (output.parent / payload["frames"][2]["overlay_path"]).is_file()


def test_predict_frames_refuses_existing_output(tmp_path: Path) -> None:
    (tmp_path / "run").mkdir()
    adapter = FakeAdapter(_metadata(), [])

    with pytest.raises(PredictionRunError, match="refusing to overwrite"):
        predict_frames(adapter, _frames_manifest(tmp_path), tmp_path / "run")


def test_predict_frames_cleans_staging_on_failure(tmp_path: Path) -> None:
    manifest = _frames_manifest(tmp_path)
    (manifest.parent / "frame_0001.jpg").write_bytes(b"not a jpeg")
    adapter = FakeAdapter(_metadata(), [])

    with pytest.raises(PredictionRunError, match="Unable to read frame"):
        predict_frames(adapter, manifest, tmp_path / "run")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["frames"]


# --- CLI -------------------------------------------------------------------------


def test_cli_models_list_and_fetch_consent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_config(tmp_path, {"m": _entry()}, "m")

    assert main(["models", "list", "--config", str(config)]) == 0
    assert "* m\tfake:FakeNet@1.0\tapproved" in capsys.readouterr().out

    assert main(["models", "fetch", "--config", str(config)]) == 2
    assert "--accept-license" in capsys.readouterr().err


# --- approved operating point (D015) --------------------------------------------


def test_repository_config_applies_the_approved_operating_point() -> None:
    _, entry = load_models_config(REPO_CONFIG).entry("rfdetr_medium_coco")

    assert entry.inference.min_detection_confidence == 0.3
    assert entry.inference.confident_detection_confidence == 0.5
    assert entry.inference.input_shape == (704, 1248)


def test_confident_threshold_cannot_be_below_the_floor(tmp_path: Path) -> None:
    entry = _entry()
    entry["inference"] = {**entry["inference"], "confident_detection_confidence": 0.2}

    with pytest.raises(ConfigError, match="must not be below"):
        load_models_config(_write_config(tmp_path, {"m": entry}, "m"))


def test_build_detector_overrides_floor_and_shape_for_one_build(
    tmp_path: Path, fake_adapter_registered: list[FakeAdapter]
) -> None:
    config = load_models_config(_write_config(tmp_path, {"m": _entry()}, "m"))
    key, entry = config.entry()
    fetch_weights(
        config.cache_dir, key, entry, accept_license=True, opener=_opener(WEIGHTS)
    )

    default = build_detector(config)
    tuned = build_detector(config, min_detection_confidence=0.1, input_shape=(64, 96))

    assert default.metadata.min_detection_confidence == 0.3
    assert default.metadata.input_shape is None
    assert tuned.metadata.min_detection_confidence == 0.1
    assert tuned.metadata.input_shape == (64, 96)


def test_predict_frames_applies_and_records_roi(tmp_path: Path) -> None:
    adapter = FakeAdapter(_metadata(), [_raw("sports ball", 0.8, (1, 1, 4, 4))])
    roi = Roi(x1=10, y1=5, x2=30, y2=20)

    output = predict_frames(
        adapter, _frames_manifest(tmp_path), tmp_path / "run", roi=roi
    )

    payload = json.loads(output.read_text())
    assert payload["roi"] == {"x1": 10, "y1": 5, "x2": 30, "y2": 20}
    assert adapter.inputs[0].shape == (15, 20, 3)
    assert payload["frames"][0]["detections"][0]["bbox_xyxy"] == [11, 6, 14, 9]


def test_cli_rejects_malformed_roi(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["models", "predict", "--frames-manifest", "x", "--out", "y",
              "--roi", "5,5,1,1"])  # fmt: skip

    assert exc_info.value.code == 2
    assert "positive area" in capsys.readouterr().err
