"""Jersey-number crop labels (TASK 028, teams/players extension, D038).

``number_crop_labels.json`` holds ≈ 200 crops of the detector's ``number``
boxes sampled from the TASK 024 probe. Each crop has an optional draft label
(written by Claude from the image, without any OCR, so the ground truth stays
independent of the readers it measures) and the human label that counts as
ground truth once reviewed. Labels are the digits as printed (``"0"``,
``"22"``), ``illegible`` or ``not_number``. The file reuses the team-crop
contract (review flags, sampling record, completion) with its own crop IDs
and label values; it is a gitignored annotation under ``data/annotations/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from basketvision.annotation.schema import SourceVideo
from basketvision.annotation.teams import TeamCrop, TeamCropManifest, _load

ILLEGIBLE = "illegible"
NOT_NUMBER = "not_number"
NUMBER_LABEL_PATTERN = rf"^([0-9]{{1,2}}|{ILLEGIBLE}|{NOT_NUMBER})$"
NUMBER_LABEL_HELP = {
    ILLEGIBLE: "numero presente ma non leggibile con certezza",
    NOT_NUMBER: "il riquadro non contiene un numero di maglia",
}


class NumberCrop(TeamCrop):
    crop_id: str = Field(pattern=r"^num_\d{4}$")
    detector_class: Literal["number"] = "number"
    draft_label: str | None = Field(default=None, pattern=NUMBER_LABEL_PATTERN)
    label: str | None = Field(default=None, pattern=NUMBER_LABEL_PATTERN)


class NumberCropManifest(TeamCropManifest):
    crops: list[NumberCrop]  # type: ignore[assignment]


def is_number(label: str | None) -> bool:
    return label is not None and label.isdigit()


def load_number_crops(
    path: str | Path, source_video: SourceVideo
) -> NumberCropManifest:
    return _load(Path(path), NumberCropManifest, source_video)
