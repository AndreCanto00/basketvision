"""Jersey-number reading on the detector's ``number`` boxes (TASK 028, D038).

The detector (v13) finds *where* a number is; a text recognizer reads *which*
number. The recognizer here is EasyOCR's ``english_g2`` model used alone
(no text detector): each number box, with a margin, is converted to grey and
read with the digits 0-9 allowed. A reading is kept only when it is one or
two digits.

Two ways to use the readings are measured against the human labels:

- **single:** one box, one reading, accepted above an OCR confidence;
- **temporal vote:** the readings of the number boxes of the same player
  track within a time window; a number is accepted only when enough
  confident readings agree.

This module has no video I/O; ``numbers_run`` decodes the frames.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import yaml
from pydantic import Field, ValidationError, model_validator

from basketvision.config import ConfigError, StrictConfig

Variant = Literal["gray", "gray_or_inverted"]


class RecognizerConfig(StrictConfig):
    package: Literal["easyocr"] = "easyocr"
    package_version: str = Field(min_length=1)
    model: Literal["english_g2"] = "english_g2"
    weights_path: str = Field(min_length=1)
    weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    allowlist: str = Field(pattern=r"^[0-9]+$")


class TemporalVoteConfig(StrictConfig):
    window_sec: float = Field(gt=0)
    min_player_ios: float = Field(gt=0, le=1)
    min_detection_confidence: float = Field(ge=0, le=1)
    min_ocr_confidence: float = Field(ge=0, le=1)
    min_agreeing: int = Field(ge=1)
    min_share: float = Field(gt=0, le=1)


class NumberReadingConfig(StrictConfig):
    schema_version: Literal["1.0"] = "1.0"
    recognizer: RecognizerConfig
    margin: float = Field(ge=0)
    variants: list[Variant] = Field(min_length=1)
    operating_confidence: float = Field(ge=0, le=1)
    confidence_sweep: list[float] = Field(min_length=1)
    height_bands_px: list[int] = Field(min_length=1)
    detection_confidence_bands: list[float] = Field(min_length=1)
    temporal: TemporalVoteConfig

    @model_validator(mode="after")
    def ordered(self) -> NumberReadingConfig:
        for values in (
            self.confidence_sweep,
            self.height_bands_px,
            self.detection_confidence_bands,
        ):
            if list(values) != sorted(set(values)):
                raise ValueError("sweeps and bands must be strictly increasing")
        return self


def load_number_reading_config(path: str | Path) -> NumberReadingConfig:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return NumberReadingConfig.model_validate(payload)
    except OSError as exc:
        raise ConfigError(f"Unable to read '{config_path}': {exc}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(
            f"Invalid number reading config '{config_path}': {exc}"
        ) from exc


@dataclass(frozen=True)
class Reading:
    text: str | None  # one or two digits, or None
    confidence: float
    raw: str


def normalize(text: str) -> str | None:
    """The digits read, when they form a jersey number (1-2 digits)."""
    digits = "".join(c for c in text if c.isdigit())
    return digits if 1 <= len(digits) <= 2 and digits == text.strip() else None


def crop_box(
    frame: np.ndarray, box: list[int] | tuple[int, ...], margin: float
) -> np.ndarray | None:
    x1, y1, x2, y2 = box
    mx, my = round((x2 - x1) * margin), round((y2 - y1) * margin)
    height, width = frame.shape[:2]
    crop = frame[
        max(0, y1 - my) : min(height, y2 + my),
        max(0, x1 - mx) : min(width, x2 + mx),
    ]
    return crop if crop.shape[0] >= 4 and crop.shape[1] >= 4 else None


def grey_variants(crop_rgb: np.ndarray, variant: Variant) -> list[np.ndarray]:
    grey = cv2.cvtColor(np.ascontiguousarray(crop_rgb), cv2.COLOR_RGB2GRAY)
    return [grey] if variant == "gray" else [grey, 255 - grey]


class NumberReader:
    """EasyOCR recognizer alone, offline, weights verified by SHA-256."""

    def __init__(self, config: RecognizerConfig) -> None:
        weights = Path(config.weights_path)
        if not weights.is_file():
            raise ConfigError(f"Missing recognizer weights '{weights}'.")
        digest = hashlib.sha256(weights.read_bytes()).hexdigest()
        if digest != config.weights_sha256:
            raise ConfigError(f"SHA-256 mismatch for '{weights}'.")
        import easyocr  # heavy import, only when reading

        self.config = config
        self._reader = easyocr.Reader(
            ["en"],
            gpu=False,
            model_storage_directory=str(weights.parent),
            download_enabled=False,
            detector=False,
            verbose=False,
        )

    def read_grey(self, grey: np.ndarray) -> Reading:
        results = self._reader.recognize(
            grey, allowlist=self.config.allowlist, detail=1
        )
        if not results:
            return Reading(None, 0.0, "")
        _, raw, confidence = max(results, key=lambda r: float(r[2]))
        return Reading(normalize(raw), float(confidence), raw)

    def read(self, crop_rgb: np.ndarray, variant: Variant) -> Reading:
        """Best valid reading over the variant's grey images."""
        readings = [self.read_grey(g) for g in grey_variants(crop_rgb, variant)]
        valid = [r for r in readings if r.text is not None]
        return max(valid or readings, key=lambda r: r.confidence)


def vote(readings: list[Reading], config: TemporalVoteConfig) -> str | None:
    """The number most confident readings agree on, or None."""
    texts = [
        r.text
        for r in readings
        if r.text is not None and r.confidence >= config.min_ocr_confidence
    ]
    if not texts:
        return None
    text, count = Counter(texts).most_common(1)[0]
    if count >= config.min_agreeing and count / len(texts) >= config.min_share:
        return text
    return None


def outcome(label: str, text: str | None) -> str:
    """correct / wrong / abstained for a legible label; false_reading / abstained
    for an illegible crop or a box that is not a number."""
    if text is None:
        return "abstained"
    if label.isdigit():
        return "correct" if text == label else "wrong"
    return "false_reading"


def score(pairs: list[tuple[str, str | None]]) -> dict[str, Any]:
    """Counts and rates for (human label, accepted reading) pairs."""
    legible = [(label, text) for label, text in pairs if label.isdigit()]
    other = [(label, text) for label, text in pairs if not label.isdigit()]
    counts = Counter(outcome(label, text) for label, text in legible)
    read = counts["correct"] + counts["wrong"]
    false_readings = sum(1 for _, text in other if text is not None)
    return {
        "legible": len(legible),
        "correct": counts["correct"],
        "wrong": counts["wrong"],
        "abstained": counts["abstained"],
        "precision": counts["correct"] / read if read else None,
        "coverage": read / len(legible) if legible else None,
        "accuracy": counts["correct"] / len(legible) if legible else None,
        "not_legible": len(other),
        "false_readings_on_not_legible": false_readings,
    }


def accepted(reading: Reading, threshold: float) -> str | None:
    return reading.text if reading.confidence >= threshold else None


def band_key(value: float, bands: list[float] | list[int]) -> str:
    """``<b0``, ``b0-b1``, …, ``>=bn`` (bands are lower bounds)."""
    if value < bands[0]:
        return f"<{bands[0]:g}"
    for low, high in pairwise(bands):
        if low <= value < high:
            return f"{low:g}-{high:g}"
    return f">={bands[-1]:g}"


def band_keys(bands: list[float] | list[int]) -> list[str]:
    """Every ``band_key`` of ``bands``, in increasing order."""
    return [
        f"<{bands[0]:g}",
        *(f"{low:g}-{high:g}" for low, high in pairwise(bands)),
        f">={bands[-1]:g}",
    ]
