"""Acquire a Roboflow model package for offline use (D029).

The package is downloaded once with ``inference-models`` into
``<cache_dir>/roboflow`` and its files are copied next to the pinned weights
(``<cache_dir>/<model_key>/<revision>/``), where the adapter loads them
offline. The Roboflow API key is read from ``ROBOFLOW_API_KEY`` only; it is
never written to files, logs or the provenance record.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from basketvision.config import ModelEntry
from basketvision.models.adapters.roboflow_inference import REQUIRED_FILES
from basketvision.models.cache import (
    PROVENANCE_FILENAME,
    ModelCacheError,
    _require_approved,
    verify_weights,
    weights_path,
)
from basketvision.utils.files import atomic_write_text

PACKAGE_FILES = (*REQUIRED_FILES, "model_type.json")
API_KEY_VARIABLE = "ROBOFLOW_API_KEY"

# (model_id, package_id, api_key, download_root) -> downloaded package directory
Downloader = Callable[[str, str, str, Path], Path]


def _inference_models_download(
    model_id: str, package_id: str, api_key: str, download_root: Path
) -> Path:
    # inference-models reads its cache location once, at import time.
    os.environ["INFERENCE_HOME"] = str(download_root.resolve())
    import torch
    from inference_models import AutoModel, configuration

    if Path(configuration.INFERENCE_HOME).resolve() != download_root.resolve():
        raise ModelCacheError(
            "inference-models was imported before its cache was configured; "
            "run `basketvision models fetch` in a fresh process."
        )
    AutoModel.from_pretrained(
        model_id,
        api_key=api_key,
        model_package_id=package_id,
        device=torch.device("cpu"),
    )
    found = sorted((download_root / "models-cache").glob(f"*/{package_id}"))
    if len(found) != 1:
        raise ModelCacheError(
            f"Package '{package_id}' not found once under '{download_root}' "
            f"after the download (found {len(found)})."
        )
    return found[0]


def fetch_roboflow_package(
    cache_dir: Path,
    model_key: str,
    entry: ModelEntry,
    *,
    accept_license: bool,
    downloader: Downloader = _inference_models_download,
) -> Path:
    """Download, copy and verify a Roboflow package; return the weights path.

    An existing complete package with verified weights is reused without
    network access.
    """
    _require_approved(model_key, entry)
    destination = weights_path(cache_dir, model_key, entry)
    if destination.exists():
        missing = [f for f in PACKAGE_FILES if not (destination.parent / f).is_file()]
        if missing:
            raise ModelCacheError(
                f"'{destination.parent}' is incomplete (missing {missing}); "
                "delete the directory and fetch again."
            )
        return verify_weights(cache_dir, model_key, entry)
    if not accept_license:
        raise ModelCacheError(
            f"Downloading '{model_key}' requires --accept-license "
            f"(weights license: {entry.license.weights}; "
            f"commercial use: {entry.license.commercial_use})."
        )
    weights = entry.weights
    if not weights.provider_model_id or not weights.provider_package_id:
        raise ModelCacheError(
            f"Model '{model_key}' declares no provider_model_id/provider_package_id."
        )
    if weights.sha256 is None:
        raise ModelCacheError(
            f"Model '{model_key}' has no pinned SHA-256; refusing an "
            "unverifiable download."
        )
    api_key = os.environ.get(API_KEY_VARIABLE)
    if not api_key:
        raise ModelCacheError(
            f"Set {API_KEY_VARIABLE} for this command only, e.g. "
            f"{API_KEY_VARIABLE}=$(security find-generic-password -s "
            "basketvision-roboflow -w) basketvision models fetch "
            f"{model_key} --accept-license"
        )

    try:
        package_dir = downloader(
            weights.provider_model_id,
            weights.provider_package_id,
            api_key,
            cache_dir / "roboflow",
        )
    except ModelCacheError:
        raise
    except Exception as exc:  # provider errors: never echo the key
        raise ModelCacheError(
            f"Downloading '{weights.provider_model_id}' failed: "
            f"{type(exc).__name__}: {str(exc).replace(api_key, '***')}"
        ) from None

    missing = [f for f in PACKAGE_FILES if not (package_dir / f).is_file()]
    if missing:
        raise ModelCacheError(f"Downloaded package lacks {missing}.")
    source_weights = package_dir / weights.filename
    digest = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    with source_weights.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
            md5.update(chunk)
    size = source_weights.stat().st_size
    problems = []
    if digest.hexdigest() != weights.sha256:
        problems.append(f"sha256 {digest.hexdigest()} != {weights.sha256}")
    if weights.md5 is not None and md5.hexdigest() != weights.md5:
        problems.append(f"md5 {md5.hexdigest()} != {weights.md5}")
    if weights.size_bytes is not None and size != weights.size_bytes:
        problems.append(f"size {size} != {weights.size_bytes}")
    if problems:
        raise ModelCacheError(
            f"Downloaded package for '{model_key}' failed verification: "
            + "; ".join(problems)
        )

    destination.parent.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=destination.parent.parent, prefix=".fetch-"))
    try:
        for name in (*PACKAGE_FILES, weights.filename):
            shutil.copy2(package_dir / name, staging / name)
        if destination.parent.exists():
            raise ModelCacheError(
                f"'{destination.parent}' appeared during the download; "
                "refusing to overwrite."
            )
        staging.rename(destination.parent)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    provenance = {
        "model_key": model_key,
        "variant": entry.variant,
        "revision": entry.revision,
        "package": entry.package,
        "url": weights.url,
        "provider_model_id": weights.provider_model_id,
        "provider_package_id": weights.provider_package_id,
        "files": [*PACKAGE_FILES, weights.filename],
        "size_bytes": size,
        "md5": md5.hexdigest(),
        "sha256": digest.hexdigest(),
        "license": entry.license.model_dump(),
        "approval": entry.approval.model_dump() if entry.approval else None,
        "fetched_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    atomic_write_text(
        destination.parent / PROVENANCE_FILENAME,
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
    )
    return destination


__all__ = ["API_KEY_VARIABLE", "PACKAGE_FILES", "fetch_roboflow_package"]
