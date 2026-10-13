from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from basketvision.config import load_models_config
from basketvision.models.cache import PROVENANCE_FILENAME, ModelCacheError
from basketvision.models.roboflow_fetch import PACKAGE_FILES, fetch_roboflow_package

WEIGHTS = b"fake-package-weights" * 1000
PACKAGE_ID = "0" * 32
KEY = "secret-key-123"


def _config(tmp_path: Path):
    entry = {
        "adapter": "roboflow_inference",
        "variant": "rfdetr-medium",
        "revision": "1.0",
        "approved": True,
        "approval": {"decision": "D999", "date": "2026-10-13"},
        "license": {
            "code": "Apache-2.0",
            "weights": "CC-BY-4.0",
            "commercial_use": "restricted",
        },
        "weights": {
            "filename": "weights.pth",
            "url": "https://example.invalid/project",
            "sha256": hashlib.sha256(WEIGHTS).hexdigest(),
            "size_bytes": len(WEIGHTS),
            "provider_model_id": "project/13",
            "provider_package_id": PACKAGE_ID,
        },
        "inference": {
            "device_priority": ["cpu"],
            "min_detection_confidence": 0.3,
            "classes": ["ball"],
        },
    }
    path = tmp_path / "models.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "active_detector": "m",
                "cache_dir": str(tmp_path / "cache"),
                "models": {"m": entry},
            }
        )
    )
    config = load_models_config(path)
    return config, *config.entry()


def _downloader(tmp_path: Path, weights: bytes = WEIGHTS, calls: list | None = None):
    def download(model_id: str, package_id: str, api_key: str, root: Path) -> Path:
        if calls is not None:
            calls.append((model_id, package_id, api_key, root))
        package = tmp_path / "download" / package_id
        package.mkdir(parents=True, exist_ok=True)
        for name in PACKAGE_FILES:
            (package / name).write_text("{}")
        (package / "weights.pth").write_bytes(weights)
        return package

    return download


def test_fetch_copies_verifies_and_never_records_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ROBOFLOW_API_KEY", KEY)
    config, key, entry = _config(tmp_path)
    calls: list = []

    path = fetch_roboflow_package(
        config.cache_dir, key, entry, accept_license=True,
        downloader=_downloader(tmp_path, calls=calls),
    )  # fmt: skip

    assert path == config.cache_dir / "m" / "1.0" / "weights.pth"
    assert path.read_bytes() == WEIGHTS
    assert all((path.parent / name).is_file() for name in PACKAGE_FILES)
    assert calls == [("project/13", PACKAGE_ID, KEY, config.cache_dir / "roboflow")]
    provenance = (path.parent / PROVENANCE_FILENAME).read_text()
    assert KEY not in provenance
    assert json.loads(provenance)["provider_package_id"] == PACKAGE_ID

    # Second call: verified cache, no network.
    def forbidden(*args: object) -> Path:
        raise AssertionError("network must not be touched")

    assert (
        fetch_roboflow_package(
            config.cache_dir, key, entry, accept_license=False, downloader=forbidden
        )
        == path
    )


def test_fetch_requires_license_and_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, key, entry = _config(tmp_path)
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
    with pytest.raises(ModelCacheError, match="--accept-license"):
        fetch_roboflow_package(config.cache_dir, key, entry, accept_license=False)
    with pytest.raises(ModelCacheError, match="ROBOFLOW_API_KEY"):
        fetch_roboflow_package(config.cache_dir, key, entry, accept_license=True)


def test_fetch_rejects_tampered_weights_and_hides_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ROBOFLOW_API_KEY", KEY)
    config, key, entry = _config(tmp_path)
    with pytest.raises(ModelCacheError, match="failed verification"):
        fetch_roboflow_package(
            config.cache_dir, key, entry, accept_license=True,
            downloader=_downloader(tmp_path, weights=b"x" + WEIGHTS[1:]),
        )  # fmt: skip
    assert not (config.cache_dir / "m" / "1.0").exists()

    def failing(*args: object) -> Path:
        raise RuntimeError(f"401 for api_key={KEY}")

    with pytest.raises(ModelCacheError) as error:
        fetch_roboflow_package(
            config.cache_dir, key, entry, accept_license=True, downloader=failing
        )
    assert KEY not in str(error.value) and "***" in str(error.value)
