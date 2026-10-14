"""Team crop labels and shooter drafts (TASK 025, teams/players extension).

``team_crop_labels.json`` holds ≈ 300 player crops sampled from the TASK 024
probe, each with an optional draft label (written by Claude from the image,
D035) and the human label that counts as ground truth once reviewed.
``shooter_drafts.json`` holds Claude's draft of the shooter's team and number
per annotated shot; the reviewed values go into ``ground_truth.json`` 1.1, the
drafts never do. Both files are gitignored annotations under
``data/annotations/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError, model_validator

from basketvision.annotation.roster import RosterManifest
from basketvision.annotation.schema import (
    ID_PATTERN,
    JERSEY_NUMBER_PATTERN,
    SourceVideo,
    StrictModel,
)
from basketvision.errors import BasketVisionError
from basketvision.utils.files import atomic_write_text

# Crop labels besides the roster's team IDs.
FIXED_CROP_LABELS = ("referee", "other", "not_evaluable")
CROP_LABEL_HELP = {
    "referee": "arbitro",
    "other": "altra persona (panchina, pubblico, staff) o non una persona",
    "not_evaluable": "non valutabile (sfocato, occluso, squadra non visibile)",
}

Model = TypeVar("Model", bound=BaseModel)


class TeamLabelStorageError(BasketVisionError):
    """Raised when crop labels or shooter drafts cannot be loaded or stored."""


class TeamCrop(StrictModel):
    crop_id: str = Field(pattern=r"^crop_\d{4}$")
    image: str = Field(min_length=1)  # relative to the labels file
    decode_index: int = Field(ge=0)
    source_time_sec: float = Field(ge=0)
    sample_set: Literal["whole_video_1fps", "shot_windows"]
    box_xyxy: tuple[int, int, int, int]
    detector_class: str = Field(min_length=1)
    detection_confidence: float = Field(ge=0, le=1)
    draft_label: str | None = Field(default=None, pattern=ID_PATTERN)
    draft_annotator: str | None = Field(default=None, min_length=1)
    label: str | None = Field(default=None, pattern=ID_PATTERN)
    annotator: str | None = Field(default=None, min_length=1)
    reviewed: bool = False

    @model_validator(mode="after")
    def consistent(self) -> TeamCrop:
        if (self.draft_label is None) != (self.draft_annotator is None):
            raise ValueError("a draft label needs its annotator and vice versa")
        if self.reviewed != (self.label is not None and self.annotator is not None):
            raise ValueError("a reviewed crop needs a label and an annotator")
        if self.label is not None and not self.reviewed:
            raise ValueError("a crop label is set only when reviewed")
        return self


class CropSampling(StrictModel):
    probe_path: str
    probe_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    method: str = Field(min_length=1)
    classes: list[str] = Field(min_length=1)
    min_confidence: float = Field(ge=0, le=1)
    per_set: dict[str, int]
    margin: float = Field(ge=0)


class LabelsReview(StrictModel):
    reviewer: str = Field(min_length=1, max_length=200)
    completed: bool = False
    notes: str = Field(default="", max_length=4000)


class TeamCropManifest(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    source_video: SourceVideo
    sampling: CropSampling
    crops: list[TeamCrop]
    review: LabelsReview | None = None

    @model_validator(mode="after")
    def consistent(self) -> TeamCropManifest:
        ids = [crop.crop_id for crop in self.crops]
        if len(ids) != len(set(ids)):
            raise ValueError("crop IDs must be unique")
        if (
            self.review is not None
            and self.review.completed
            and not all(crop.reviewed for crop in self.crops)
        ):
            raise ValueError("the review can be completed only after every crop")
        return self

    @property
    def is_complete(self) -> bool:
        return (
            self.review is not None
            and self.review.completed
            and all(crop.reviewed for crop in self.crops)
        )


class ShooterDraft(StrictModel):
    event_id: str = Field(pattern=ID_PATTERN)
    team_id: str | None = Field(default=None, pattern=ID_PATTERN)
    jersey_number: str | None = Field(default=None, pattern=JERSEY_NUMBER_PATTERN)
    evidence_times_sec: list[float] = Field(default_factory=list)
    notes: str = Field(min_length=1, max_length=4000)


class ShooterDraftManifest(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    source_video: SourceVideo
    annotator: str = Field(min_length=1)
    method: str = Field(min_length=1)
    drafts: list[ShooterDraft]

    @model_validator(mode="after")
    def unique(self) -> ShooterDraftManifest:
        ids = [draft.event_id for draft in self.drafts]
        if len(ids) != len(set(ids)):
            raise ValueError("one draft per event")
        return self

    def draft(self, event_id: str) -> ShooterDraft | None:
        return next((d for d in self.drafts if d.event_id == event_id), None)


def allowed_crop_labels(roster: RosterManifest) -> list[str]:
    team_ids = [team.team_id for team in roster.teams]
    clash = set(team_ids) & set(FIXED_CROP_LABELS)
    if clash:
        raise ValueError(f"roster team IDs clash with crop labels: {sorted(clash)}")
    return [*team_ids, *FIXED_CROP_LABELS]


def check_against_roster(
    roster: RosterManifest,
    crops: TeamCropManifest | None = None,
    drafts: ShooterDraftManifest | None = None,
) -> list[str]:
    """Problems with labels or drafts that the roster does not explain."""
    problems = []
    allowed = set(allowed_crop_labels(roster))
    for crop in [] if crops is None else crops.crops:
        for value in (crop.draft_label, crop.label):
            if value is not None and value not in allowed:
                problems.append(f"{crop.crop_id}: label '{value}' is not in the roster")
    for draft in [] if drafts is None else drafts.drafts:
        try:
            roster.check_shooter(draft.team_id, draft.jersey_number)
        except ValueError as exc:
            problems.append(f"{draft.event_id}: {exc}")
    return problems


def _load(path: Path, model: type[Model], source_video: SourceVideo) -> Model:
    try:
        manifest = model.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise TeamLabelStorageError(
            f"Unable to load a valid file from '{path}': {exc}"
        ) from exc
    if manifest.source_video.id != source_video.id:  # type: ignore[attr-defined]
        raise TeamLabelStorageError(f"'{path}' belongs to a different source video.")
    return manifest


def load_team_crops(path: str | Path, source_video: SourceVideo) -> TeamCropManifest:
    return _load(Path(path), TeamCropManifest, source_video)


def load_shooter_drafts(
    path: str | Path, source_video: SourceVideo
) -> ShooterDraftManifest | None:
    """The drafts, or None when there is no draft file."""
    if not Path(path).exists():
        return None
    return _load(Path(path), ShooterDraftManifest, source_video)


def save_atomic(manifest: BaseModel, path: str | Path) -> Path:
    destination = Path(path)
    try:
        atomic_write_text(destination, manifest.model_dump_json(indent=1) + "\n")
    except OSError as exc:
        raise TeamLabelStorageError(f"Unable to save '{destination}': {exc}") from exc
    return destination


CropManifest = TypeVar("CropManifest", bound=TeamCropManifest)


def review_crops(
    manifest: CropManifest, labels: dict[str, str], annotator: str
) -> CropManifest:
    """Set the human labels of some crops (marks them reviewed)."""
    unknown = set(labels) - {crop.crop_id for crop in manifest.crops}
    if unknown:
        raise ValueError(f"unknown crops: {sorted(unknown)}")
    crops = [
        crop.model_copy(
            update={
                "label": labels[crop.crop_id],
                "annotator": annotator,
                "reviewed": True,
            }
        )
        if crop.crop_id in labels
        else crop
        for crop in manifest.crops
    ]
    return type(manifest).model_validate(
        manifest.model_copy(update={"crops": crops}).model_dump()
    )


def set_review(manifest: CropManifest, review: LabelsReview) -> CropManifest:
    return type(manifest).model_validate(
        manifest.model_copy(update={"review": review}).model_dump()
    )
