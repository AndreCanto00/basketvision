from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont
from pydantic import ValidationError

from basketvision.annotation.numbers import NumberCrop, NumberCropManifest
from basketvision.annotation.teams import TeamCropManifest, review_crops
from basketvision.config import ConfigError
from basketvision.players.numbers import (
    NumberReader,
    Reading,
    band_key,
    band_keys,
    crop_box,
    grey_variants,
    load_number_reading_config,
    normalize,
    score,
    vote,
)

REPO = Path(__file__).parents[2]
CONFIG = load_number_reading_config(REPO / "configs" / "number_reading.yaml")


def test_repository_config_loads_and_rejects_unordered_bands(tmp_path: Path) -> None:
    assert CONFIG.temporal.min_agreeing == 3
    path = tmp_path / "bad.yaml"
    path.write_text(
        (REPO / "configs" / "number_reading.yaml")
        .read_text()
        .replace("height_bands_px: [24, 32]", "height_bands_px: [32, 24]")
    )
    with pytest.raises(ConfigError):
        load_number_reading_config(path)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("2", "2"), ("22", "22"), ("07", "07"), ("", None), ("123", None), ("2 2", None)],
)
def test_normalize_keeps_one_or_two_digits(raw: str, expected: str | None) -> None:
    assert normalize(raw) == expected


def test_vote_needs_enough_agreeing_confident_readings() -> None:
    temporal = CONFIG.temporal
    agree = [Reading("4", 0.9, "4")] * 3
    assert vote(agree, temporal) == "4"
    assert vote(agree[:2], temporal) is None  # fewer than 3
    # Low-confidence readings do not count, nor do invalid ones.
    weak = [Reading("4", 0.2, "4")] * 5 + [Reading(None, 0.9, "123")] * 5
    assert vote(agree[:2] + weak, temporal) is None
    # A split vote (3 of 6 = 0.5 < 0.6) abstains.
    assert vote(agree + [Reading("34", 0.9, "34")] * 3, temporal) is None


def test_score_counts_outcomes_per_label_kind() -> None:
    result = score(
        [
            ("2", "2"),
            ("2", "3"),
            ("22", None),
            ("illegible", "6"),
            ("not_number", None),
        ]
    )
    assert (result["legible"], result["correct"], result["wrong"]) == (3, 1, 1)
    assert result["abstained"] == 1
    assert result["precision"] == pytest.approx(0.5)
    assert result["coverage"] == pytest.approx(2 / 3)
    assert result["accuracy"] == pytest.approx(1 / 3)
    assert (result["not_legible"], result["false_readings_on_not_legible"]) == (2, 1)
    assert score([])["precision"] is None


def test_band_key_and_crop_helpers() -> None:
    assert [band_key(v, [24, 32]) for v in (10, 24, 31, 32, 99)] == [
        "<24",
        "24-32",
        "24-32",
        ">=32",
        ">=32",
    ]
    assert band_keys([24, 32]) == ["<24", "24-32", ">=32"]
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    assert crop_box(frame, (10, 10, 30, 50), 0.1).shape[:2] == (48, 24)
    assert crop_box(frame, (98, 98, 100, 100), 0.0) is None
    grey = grey_variants(np.full((5, 5, 3), 10, dtype=np.uint8), "gray_or_inverted")
    assert [int(g[0, 0]) for g in grey] == [10, 245]


def _crop(index: int, label: str | None = None) -> dict:
    return {
        "crop_id": f"num_{index:04d}",
        "image": f"n/num_{index:04d}.jpg",
        "decode_index": index,
        "source_time_sec": float(index),
        "sample_set": "shot_windows",
        "box_xyxy": [0, 0, 10, 20],
        "detection_confidence": 0.8,
        "draft_label": label,
        "draft_annotator": None if label is None else "claude",
    }


def _manifest(crops: list[dict]) -> dict:
    return {
        "source_video": {"id": "v", "path": "v.mp4", "duration_sec": 10.0},
        "sampling": {
            "probe_path": "p.json", "probe_sha256": "a" * 64, "method": "m",
            "classes": ["number"], "min_confidence": 0.3,
            "per_set": {"shot_windows": len(crops)}, "margin": 0.3,
        },
        "crops": crops,
    }  # fmt: skip


def test_number_crop_labels_contract() -> None:
    manifest = NumberCropManifest.model_validate(
        _manifest([_crop(1, "22"), _crop(2, "illegible"), _crop(3)])
    )
    reviewed = review_crops(manifest, {"num_0003": "not_number"}, "user")
    assert isinstance(reviewed, NumberCropManifest)
    assert reviewed.crops[2].label == "not_number" and reviewed.crops[2].reviewed
    with pytest.raises(ValidationError):
        NumberCropManifest.model_validate(_manifest([_crop(1, "team_a")]))
    with pytest.raises(ValueError):
        review_crops(manifest, {"num_0001": "123"}, "user")
    # Number crops are not team crops (different crop IDs).
    with pytest.raises(ValidationError):
        TeamCropManifest.model_validate(_manifest([_crop(1)]))
    assert NumberCrop.model_validate(_crop(1)).detector_class == "number"


@pytest.mark.skipif(
    not (REPO / CONFIG.recognizer.weights_path).is_file(),
    reason="EasyOCR english_g2 weights not in models/cache",
)
def test_reader_reads_rendered_digits_offline(monkeypatch) -> None:
    monkeypatch.chdir(REPO)
    reader = NumberReader(CONFIG.recognizer)
    image = Image.new("RGB", (120, 90), (240, 240, 240))
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 64)
    ImageDraw.Draw(image).text((18, 8), "22", fill=(200, 20, 30), font=font)
    reading = reader.read(np.asarray(image), "gray")
    assert reading.text == "22" and reading.confidence > 0.5
    # Light digits on a dark jersey: the inverted image is also tried.
    dark = Image.new("RGB", (120, 90), (10, 20, 70))
    ImageDraw.Draw(dark).text((18, 8), "34", fill=(230, 220, 40), font=font)
    assert reader.read(np.asarray(dark), "gray_or_inverted").text == "34"


def test_reader_refuses_unverified_weights(tmp_path: Path) -> None:
    weights = tmp_path / "english_g2.pth"
    weights.write_bytes(b"not the weights")
    config = CONFIG.recognizer.model_copy(update={"weights_path": str(weights)})
    with pytest.raises(ConfigError, match="SHA-256"):
        NumberReader(config)
