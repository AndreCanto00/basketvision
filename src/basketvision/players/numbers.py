"""Jersey-number reading on the detector's ``number`` boxes (TASK 028, D038).

The detector (v13) finds *where* a number is; a text recognizer reads *which*
number. The recognizer here is EasyOCR's ``english_g2`` model used alone
(no text detector): each number box, with a margin, is converted to grey and
read with the digits 0-9 allowed. A reading is kept only when it is one or
two digits.

Two ways to use the readings are measured against the human labels:

- **single:** one box, one reading, accepted above an OCR confidence and a
  detector confidence;
- **temporal vote:** the readings of the number boxes of the same player
  track within a time window, resolved by ``resolve``.

Readings can be resolved against a **closed set** of numbers per jersey
(the player list): a one-digit reading is then compatible with a two-digit
number that contains it (a lost digit, e.g. "2" for 22) and a doubled digit
with the single one ("00" for 0). The jersey is told by brightness (white
vs navy), which also selects the ``jersey_colour`` image: grey for the white
jersey, a "yellowness" image for the yellow digits on navy (D038).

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

# rgb: the colour crop as is (VLM reader only).
Variant = Literal["gray", "gray_or_inverted", "jersey_colour", "rgb"]
Jersey = Literal["light", "dark"]


class VlmRecognizerConfig(StrictConfig):
    """Roboflow's fine-tuned SmolVLM jersey reader, run locally (D041)."""

    package: Literal["inference-models"]
    package_version: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    package_id: str = Field(min_length=1)
    package_dir: str = Field(min_length=1)
    adapter_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    base_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    prompt: str = Field(min_length=1)
    max_new_tokens: int = Field(ge=1)
    device: Literal["cpu", "mps"] = "cpu"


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
    min_support: int = Field(ge=1)
    max_contradiction_share: float = Field(ge=0, lt=1)


class JerseyConfig(StrictConfig):
    # The jersey around the number: a ring of this margin (fraction of the
    # box) outside the number box. Its median brightness (mean of R, G, B)
    # at or below dark_max_brightness is the dark (navy) jersey.
    ring_margin: float = Field(gt=0)
    dark_max_brightness: float = Field(gt=0, lt=255)


class NumberReadingConfig(StrictConfig):
    schema_version: Literal["1.0"] = "1.0"
    recognizer: RecognizerConfig | VlmRecognizerConfig = Field(discriminator="package")
    margin: float = Field(ge=0)
    variants: list[Variant] = Field(min_length=1)
    operating_confidence: float = Field(ge=0, le=1)
    operating_detection_confidence: float = Field(ge=0, le=1)
    jersey: JerseyConfig
    set_modes: list[Literal["open", "labels_by_jersey"]] = Field(min_length=1)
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


def jersey_of(
    frame: np.ndarray, box: list[int] | tuple[int, ...], config: JerseyConfig
) -> Jersey:
    """Light or dark jersey from the ring of jersey around a number box (the
    box itself is mostly the digit: a big red "0" is dark)."""
    x1, y1, x2, y2 = box
    mx = round((x2 - x1) * config.ring_margin)
    my = round((y2 - y1) * config.ring_margin)
    height, width = frame.shape[:2]
    ox1, oy1 = max(0, x1 - mx), max(0, y1 - my)
    ox2, oy2 = min(width, x2 + mx), min(height, y2 + my)
    outer = frame[oy1:oy2, ox1:ox2].astype(np.float32).mean(axis=2)
    mask = np.ones(outer.shape, dtype=bool)
    mask[max(0, y1 - oy1) : y2 - oy1, max(0, x1 - ox1) : x2 - ox1] = False
    ring = outer[mask] if mask.any() else outer.ravel()
    brightness = float(np.median(ring)) if ring.size else 255.0
    return "dark" if brightness <= config.dark_max_brightness else "light"


def yellowness(crop_rgb: np.ndarray) -> np.ndarray:
    """Dark digits on white where the crop is yellow (R and G high, B low)."""
    rgb = crop_rgb.astype(np.float32)
    yellow = np.clip((rgb[..., 0] + rgb[..., 1]) / 2 - rgb[..., 2], 0, None)
    peak = float(yellow.max())
    scaled = yellow * (255.0 / peak) if peak > 0 else yellow
    return (255 - scaled).astype(np.uint8)


def grey_variants(
    crop_rgb: np.ndarray, variant: Variant, jersey: Jersey = "light"
) -> list[np.ndarray]:
    grey = cv2.cvtColor(np.ascontiguousarray(crop_rgb), cv2.COLOR_RGB2GRAY)
    if variant == "gray":
        return [grey]
    if variant == "gray_or_inverted":
        return [grey, 255 - grey]
    return [yellowness(crop_rgb)] if jersey == "dark" else [grey]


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

    def read(
        self, crop_rgb: np.ndarray, variant: Variant, jersey: Jersey = "light"
    ) -> Reading:
        """Best valid reading over the variant's grey images."""
        readings = [self.read_grey(g) for g in grey_variants(crop_rgb, variant, jersey)]
        valid = [r for r in readings if r.text is not None]
        return max(valid or readings, key=lambda r: r.confidence)


class VlmNumberReader:
    """Roboflow's ``basketball-jersey-numbers-ocr`` (SmolVLM-256M + LoRA),
    offline from the local package, weights verified by SHA-256. Reads the
    colour crop; the confidence is the product of the probabilities of the
    generated tokens (greedy decoding)."""

    def __init__(self, config: VlmRecognizerConfig) -> None:
        package = Path(config.package_dir)
        for name, expected in (
            ("adapter_model.safetensors", config.adapter_sha256),
            ("base/model.safetensors", config.base_sha256),
        ):
            path = package / name
            if not path.is_file():
                raise ConfigError(f"Missing VLM weights '{path}'.")
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise ConfigError(f"SHA-256 mismatch for '{path}'.")
        import torch
        from inference_models.models.smolvlm.smolvlm_hf import SmolVLMHF

        self.config = config
        self._torch = torch
        self._model = SmolVLMHF.from_pretrained(
            str(package), device=torch.device(config.device)
        )

    def read(
        self, crop_rgb: np.ndarray, variant: Variant = "rgb", jersey: Jersey = "light"
    ) -> Reading:
        model = self._model
        inputs = model.pre_process_generation(
            images=np.ascontiguousarray(crop_rgb),
            prompt=self.config.prompt,
            input_color_format="rgb",
        )
        with self._torch.inference_mode():
            output = model._model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.config.max_new_tokens,
                pad_token_id=model._processor.tokenizer.pad_token_id,
                eos_token_id=model._processor.tokenizer.eos_token_id,
                output_scores=True,
                return_dict_in_generate=True,
            )
        start = inputs["input_ids"].shape[-1]
        tokens = output.sequences[0, start:]
        confidence = 1.0
        for step, scores in enumerate(output.scores):
            probabilities = self._torch.softmax(scores[0].float(), dim=-1)
            confidence *= float(probabilities[tokens[step]])
        raw = model._processor.batch_decode(tokens[None], skip_special_tokens=True)[
            0
        ].strip()
        return Reading(normalize(raw), confidence, raw)


def make_reader(
    config: RecognizerConfig | VlmRecognizerConfig,
) -> NumberReader | VlmNumberReader:
    if isinstance(config, VlmRecognizerConfig):
        return VlmNumberReader(config)
    return NumberReader(config)


def compatible(text: str, number: str) -> bool:
    """Equal, or one digit of a two-digit number ("2" ~ "22", "4" ~ "34")."""
    if text == number:
        return True
    short, long = sorted((text, number), key=len)
    return len(short) == 1 and len(long) == 2 and short in long


def resolve(
    texts: list[str],
    allowed: set[str] | None,
    min_support: int,
    max_contradiction_share: float,
) -> str | None:
    """The number the readings support, or None.

    Open set (``allowed`` None): the most frequent reading. Closed set: each
    allowed number is supported by its equal and compatible readings. The
    best number needs ``min_support`` supporting readings, a unique best
    (support, exact readings), and at most ``max_contradiction_share`` of the
    readings against it (e.g. a track holding two players abstains).
    """
    if not texts:
        return None
    candidates = set(texts) if allowed is None else allowed
    ranking = sorted(
        (
            (
                sum(
                    t == c or (allowed is not None and compatible(t, c)) for t in texts
                ),
                sum(t == c for t in texts),
                c,
            )
            for c in candidates
        ),
        reverse=True,
    )
    support, exact, number = ranking[0]
    if support < min_support:
        return None
    if len(ranking) > 1 and ranking[1][:2] == (support, exact):
        return None
    if (len(texts) - support) / len(texts) > max_contradiction_share:
        return None
    return number


def vote(
    readings: list[Reading], config: TemporalVoteConfig, allowed: set[str] | None
) -> str | None:
    """Temporal vote over the confident readings of one track."""
    texts = [
        r.text
        for r in readings
        if r.text is not None and r.confidence >= config.min_ocr_confidence
    ]
    return resolve(texts, allowed, config.min_support, config.max_contradiction_share)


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
