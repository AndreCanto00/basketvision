"""Checksum-verified local cache for approved model weights.

Nothing here runs at import time. Network access happens only inside
:func:`fetch_weights`, only over HTTPS, and only after explicit consent.
"""

from __future__ import annotations

import hashlib
import json
import os
import ssl
import tempfile
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

import certifi

from basketvision.config import EncoderEntry, ModelEntry
from basketvision.errors import BasketVisionError
from basketvision.utils.files import atomic_write_text, sha256_file

PROVENANCE_FILENAME = "provenance.json"
_CHUNK_BYTES = 1024 * 1024

Opener = Callable[[str], BinaryIO]


class ModelCacheError(BasketVisionError):
    """Raised when weights are missing, unapproved, or fail verification."""


def weights_path(
    cache_dir: Path, model_key: str, entry: ModelEntry | EncoderEntry
) -> Path:
    return cache_dir / model_key / entry.revision / entry.weights.filename


def _require_approved(model_key: str, entry: ModelEntry | EncoderEntry) -> None:
    if not entry.approved:
        raise ModelCacheError(
            f"Model '{model_key}' is not approved for use; record the license "
            "decision in DECISIONS.md and set approved: true first."
        )


def verify_weights(
    cache_dir: Path, model_key: str, entry: ModelEntry | EncoderEntry
) -> Path:
    """Return the cached weights path after checking its pinned SHA-256."""
    _require_approved(model_key, entry)
    path = weights_path(cache_dir, model_key, entry)
    if not path.is_file():
        raise ModelCacheError(
            f"Weights for '{model_key}' are not cached at '{path}'. Run "
            f"`basketvision models fetch {model_key} --accept-license` first."
        )
    if entry.weights.sha256 is None:
        raise ModelCacheError(
            f"Model '{model_key}' has no pinned weights.sha256 in the configuration; "
            f"pin the value recorded in '{path.parent / PROVENANCE_FILENAME}'."
        )
    if entry.weights.size_bytes is not None:
        actual_size = path.stat().st_size
        if actual_size != entry.weights.size_bytes:
            raise ModelCacheError(
                f"Cached weights '{path}' have {actual_size} bytes; "
                f"expected {entry.weights.size_bytes}."
            )
    actual = sha256_file(path)
    if actual != entry.weights.sha256:
        raise ModelCacheError(
            f"Cached weights '{path}' failed SHA-256 verification "
            f"(expected {entry.weights.sha256}, found {actual}). Delete the file "
            "and fetch it again."
        )
    return path


def _default_opener(url: str) -> BinaryIO:
    # Verify TLS against certifi's CA bundle: uv-managed Python builds do not
    # read the macOS keychain, and verification must never be disabled.
    context = ssl.create_default_context(cafile=certifi.where())
    return urllib.request.urlopen(url, timeout=60, context=context)


def fetch_weights(
    cache_dir: Path,
    model_key: str,
    entry: ModelEntry | EncoderEntry,
    *,
    accept_license: bool,
    opener: Opener = _default_opener,
) -> Path:
    """Download approved weights once, verify every published checksum, and record
    provenance. Existing verified weights are reused without network access."""
    _require_approved(model_key, entry)
    if not accept_license:
        raise ModelCacheError(
            f"Downloading '{model_key}' requires --accept-license "
            f"(weights license: {entry.license.weights})."
        )
    if not entry.weights.url.startswith("https://"):
        raise ModelCacheError("Model weights may only be downloaded over HTTPS.")
    if entry.weights.md5 is None and entry.weights.sha256 is None:
        raise ModelCacheError(
            f"Model '{model_key}' declares no publisher MD5 or pinned SHA-256; "
            "refusing an unverifiable download."
        )

    destination = weights_path(cache_dir, model_key, entry)
    if destination.exists():
        if entry.weights.sha256 is not None:
            return verify_weights(cache_dir, model_key, entry)
        raise ModelCacheError(
            f"'{destination}' already exists but no SHA-256 is pinned; pin it or "
            "delete the file before fetching again."
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    size = 0
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".part",
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with opener(entry.weights.url) as response, temporary_path.open("wb") as out:
            for chunk in iter(lambda: response.read(_CHUNK_BYTES), b""):
                out.write(chunk)
                md5.update(chunk)
                sha256.update(chunk)
                size += len(chunk)
            out.flush()
            os.fsync(out.fileno())
        problems = []
        if entry.weights.size_bytes is not None and size != entry.weights.size_bytes:
            problems.append(f"size {size} != {entry.weights.size_bytes}")
        if entry.weights.md5 is not None and md5.hexdigest() != entry.weights.md5:
            problems.append(f"md5 {md5.hexdigest()} != {entry.weights.md5}")
        if (
            entry.weights.sha256 is not None
            and sha256.hexdigest() != entry.weights.sha256
        ):
            problems.append(f"sha256 {sha256.hexdigest()} != {entry.weights.sha256}")
        if problems:
            raise ModelCacheError(
                f"Downloaded weights for '{model_key}' failed verification: "
                + "; ".join(problems)
            )
        os.replace(temporary_path, destination)
    except OSError as exc:
        raise ModelCacheError(f"Unable to download '{model_key}': {exc}") from exc
    finally:
        temporary_path.unlink(missing_ok=True)

    provenance = {
        "model_key": model_key,
        "variant": entry.variant,
        "revision": entry.revision,
        "package": entry.package,
        "url": entry.weights.url,
        "filename": entry.weights.filename,
        "size_bytes": size,
        "md5": md5.hexdigest(),
        "sha256": sha256.hexdigest(),
        "license": entry.license.model_dump(),
        "approval": entry.approval.model_dump() if entry.approval else None,
        "fetched_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    atomic_write_text(
        destination.parent / PROVENANCE_FILENAME,
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
    )
    return destination


def cache_status(
    cache_dir: Path, model_key: str, entry: ModelEntry | EncoderEntry
) -> str:
    """Cheap status for listings: does not hash the file."""
    path = weights_path(cache_dir, model_key, entry)
    if not path.is_file():
        return "missing"
    if entry.weights.size_bytes is not None and (
        path.stat().st_size != entry.weights.size_bytes
    ):
        return "size-mismatch"
    return "cached" if entry.weights.sha256 else "cached-unpinned"
