"""Identity labels of player crops in the test span (TASK 027, D038).

``identity_crop_labels.json`` holds ≈ 300 player and referee crops sampled
from the whole-video detections in 30-175 s (after the enrolment span). Each
crop gets the identity of its main person as seen in the crop: a roster team
and its jersey number (``team_a#6``), the team with the number not visible
(``team_a#?``), or ``referee`` / ``other`` / ``not_evaluable``. Claude drafts
by eye, before running the identity method; the user's reviewed label is
the ground truth. Same contract as the team crops otherwise.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from basketvision.annotation.schema import SourceVideo
from basketvision.annotation.teams import TeamCrop, TeamCropManifest, _load

UNKNOWN_NUMBER = "?"
IDENTITY_LABEL_PATTERN = (
    r"^([A-Za-z0-9][A-Za-z0-9_-]{0,63}#([0-9]{1,2}|\?)"
    r"|referee|other|not_evaluable)$"
)


class IdentityCrop(TeamCrop):
    crop_id: str = Field(pattern=r"^idc_\d{4}$")
    sample_set: Literal["all_frames"] = "all_frames"  # type: ignore[assignment]
    draft_label: str | None = Field(default=None, pattern=IDENTITY_LABEL_PATTERN)
    label: str | None = Field(default=None, pattern=IDENTITY_LABEL_PATTERN)


class IdentityCropManifest(TeamCropManifest):
    crops: list[IdentityCrop]  # type: ignore[assignment]


def split_label(label: str) -> tuple[str | None, str | None]:
    """(team_id, number) of a label; number None when unknown or no team."""
    if "#" not in label:
        return None, None
    team_id, number = label.split("#", 1)
    return team_id, None if number == UNKNOWN_NUMBER else number


def load_identity_crops(
    path: str | Path, source_video: SourceVideo
) -> IdentityCropManifest:
    return _load(Path(path), IdentityCropManifest, source_video)
