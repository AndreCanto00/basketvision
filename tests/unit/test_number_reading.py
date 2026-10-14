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
    compatible,
    crop_box,
    grey_variants,
    jersey_of,
    load_number_reading_config,
    normalize,
    resolve,
    score,
    vote,
    yellowness,
)

REPO = Path(__file__).parents[2]
CONFIG = load_number_reading_config(REPO / "configs" / "number_reading.yaml")


def test_repository_config_loads_and_rejects_unordered_bands(tmp_path: Path) -> None:
    assert CONFIG.temporal.min_support == 3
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


def test_vote_needs_enough_supporting_confident_readings() -> None:
    temporal = CONFIG.temporal
    agree = [Reading("4", 0.9, "4")] * 3
    assert vote(agree, temporal, None) == "4"
    assert vote(agree[:2], temporal, None) is None  # fewer than 3
    # Low-confidence readings do not count, nor do invalid ones.
    weak = [Reading("4", 0.2, "4")] * 5 + [Reading(None, 0.9, "123")] * 5
    assert vote(agree[:2] + weak, temporal, None) is None
    # A track holding two players (3 vs 3) abstains.
    assert vote(agree + [Reading("34", 0.9, "34")] * 3, temporal, None) is None


def test_compatible_numbers() -> None:
    assert compatible("2", "22") and compatible("4", "34") and compatible("00", "0")
    assert not compatible("3", "22") and not compatible("12", "21")
    assert not compatible("2", "3")


def test_resolve_with_a_closed_set() -> None:
    navy = {"4", "22", "34", "64"}
    # A lost digit maps to the only compatible number of the jersey.
    assert resolve(["2"] * 9 + ["22"] * 2, navy, 3, 0.4) == "22"
    assert resolve(["2"], navy, 1, 0.0) == "22"
    # "4" fits 4, 34 and 64: the exact readings decide; alone it is 4.
    assert resolve(["3", "34", "4", "3"], navy, 3, 0.4) == "34"
    assert resolve(["4"], navy, 1, 0.0) == "4"
    # Not in the set and not compatible: no number.
    assert resolve(["7"], navy, 1, 0.0) is None
    # Open set: the plain majority, "2" stays "2".
    assert resolve(["2"] * 9 + ["22"] * 2, None, 3, 0.4) == "2"
    # Two players in one track: too many readings against the best.
    assert resolve(["0"] * 14 + ["64"] * 10, {"0", "64"}, 3, 0.4) is None
    assert resolve([], None, 1, 0.0) is None


def test_jersey_and_yellowness() -> None:
    jersey = CONFIG.jersey
    navy = np.zeros((20, 10, 3), dtype=np.uint8)
    navy[...] = (15, 20, 70)
    navy[5:15, 3:7] = (220, 210, 40)  # yellow digit
    assert jersey_of(navy, (3, 5, 7, 15), jersey) == "dark"
    white = np.full((40, 40, 3), 200, dtype=np.uint8)
    white[10:30, 10:30] = (200, 20, 30)  # a big red digit filling the box
    assert jersey_of(white, (10, 10, 30, 30), jersey) == "light"
    image = yellowness(navy)
    assert image[10, 5] == 0 and image[0, 0] == 255  # dark digit on white
    (only,) = grey_variants(navy, "jersey_colour", "dark")
    assert np.array_equal(only, image)
    assert len(grey_variants(white, "jersey_colour", "light")) == 1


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
    assert reader.read(np.asarray(dark), "jersey_colour", "dark").text == "34"


def test_reader_refuses_unverified_weights(tmp_path: Path) -> None:
    weights = tmp_path / "english_g2.pth"
    weights.write_bytes(b"not the weights")
    config = CONFIG.recognizer.model_copy(update={"weights_path": str(weights)})
    with pytest.raises(ConfigError, match="SHA-256"):
        NumberReader(config)


def test_vlm_reader_config_and_weights_check(tmp_path: Path) -> None:
    from basketvision.players.numbers import VlmRecognizerConfig, make_reader

    vlm = load_number_reading_config(REPO / "configs" / "number_reading_vlm.yaml")
    assert isinstance(vlm.recognizer, VlmRecognizerConfig)
    assert vlm.variants == ["rgb"]
    # Missing or altered weights are refused before any model is loaded.
    package = tmp_path / "package"
    (package / "base").mkdir(parents=True)
    config = vlm.recognizer.model_copy(update={"package_dir": str(package)})
    with pytest.raises(ConfigError, match="Missing"):
        make_reader(config)
    (package / "adapter_model.safetensors").write_bytes(b"x")
    with pytest.raises(ConfigError, match="SHA-256"):
        make_reader(config)
    # The EasyOCR config still selects EasyOCR.
    assert not isinstance(CONFIG.recognizer, VlmRecognizerConfig)
