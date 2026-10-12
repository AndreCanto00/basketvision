"""Manually initialized hoop ROIs per scene (TASK 010).

Each entry is a human observation at ``keyframe_sec`` with an explicit validity
interval on the source timeline. Outside every interval the hoop position is
*unknown*: nothing is presumed. Propagation between keyframes is TASK 011.
"""

from __future__ import annotations

from enum import StrEnum
from itertools import pairwise
from pathlib import Path

from pydantic import Field, ValidationError, model_validator

from basketvision.annotation.schema import SourceVideo, StrictModel
from basketvision.errors import BasketVisionError
from basketvision.models.base import Roi
from basketvision.utils.files import atomic_write_text

MIN_HOOP_BOX_PX = 8


class HoopRoiStorageError(BasketVisionError):
    """Raised when hoop ROIs cannot be loaded or stored safely."""


class HoopStatus(StrEnum):
    VISIBLE = "visible"
    NOT_VISIBLE = "not_visible"


class HoopSide(StrEnum):
    LEFT = "left"
    RIGHT = "right"


class HoopRoiEntry(StrictModel):
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    keyframe_sec: float = Field(ge=0)
    valid_from_sec: float = Field(ge=0)
    valid_to_sec: float = Field(ge=0)
    status: HoopStatus
    side: HoopSide | None = None
    box: Roi | None = None
    annotator: str = Field(min_length=1, max_length=200)
    notes: str = Field(default="", max_length=2000)

    @model_validator(mode="after")
    def validate_entry(self) -> HoopRoiEntry:
        if not self.valid_from_sec <= self.keyframe_sec <= self.valid_to_sec:
            raise ValueError("keyframe_sec must lie inside the validity interval")
        if self.valid_to_sec <= self.valid_from_sec:
            raise ValueError("the validity interval must have a positive length")
        if self.status is HoopStatus.VISIBLE:
            if self.box is None or self.side is None:
                raise ValueError("a visible hoop needs both a box and a side")
            if min(self.box.x2 - self.box.x1, self.box.y2 - self.box.y1) < (
                MIN_HOOP_BOX_PX
            ):
                raise ValueError(
                    f"the hoop box must be at least {MIN_HOOP_BOX_PX} px wide and high"
                )
        elif self.box is not None:
            raise ValueError("a not-visible hoop cannot have a box")
        return self


class HoopRoiManifest(StrictModel):
    schema_version: str = Field(default="1.0", pattern=r"^1\.0$")
    source_video: SourceVideo
    frame_width_px: int = Field(gt=0)
    frame_height_px: int = Field(gt=0)
    entries: list[HoopRoiEntry] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_manifest(self) -> HoopRoiManifest:
        ids = [entry.id for entry in self.entries]
        if len(ids) != len(set(ids)):
            raise ValueError("hoop ROI entry IDs must be unique")
        for entry in self.entries:
            if entry.valid_to_sec > self.source_video.duration_sec + 1e-6:
                raise ValueError(f"entry '{entry.id}' ends after the source video")
            if entry.box is not None and (
                entry.box.x2 > self.frame_width_px
                or entry.box.y2 > self.frame_height_px
            ):
                raise ValueError(f"entry '{entry.id}' box exceeds the frame")
        ordered = sorted(self.entries, key=lambda e: e.valid_from_sec)
        for previous, current in pairwise(ordered):
            if current.valid_from_sec < previous.valid_to_sec:
                raise ValueError(
                    f"validity intervals of '{previous.id}' and '{current.id}' overlap"
                )
        return self

    def entry_at(self, time_sec: float) -> HoopRoiEntry | None:
        """The entry whose interval contains ``time_sec``; None means unknown."""
        for entry in self.entries:
            if entry.valid_from_sec <= time_sec < entry.valid_to_sec:
                return entry
        return None

    def coverage(self, start_sec: float, end_sec: float) -> dict[str, float]:
        """Seconds of [start, end) that are visible, not visible, or unknown."""
        totals = {status.value: 0.0 for status in HoopStatus}
        for entry in self.entries:
            overlap = min(end_sec, entry.valid_to_sec) - max(
                start_sec, entry.valid_from_sec
            )
            if overlap > 0:
                totals[entry.status.value] += overlap
        totals["unknown"] = max(0.0, (end_sec - start_sec) - sum(totals.values()))
        return totals


def next_entry_id(manifest: HoopRoiManifest) -> str:
    existing = {entry.id for entry in manifest.entries}
    index = 1
    while f"hoop_{index:04d}" in existing:
        index += 1
    return f"hoop_{index:04d}"


def _with_entries(
    manifest: HoopRoiManifest, entries: list[HoopRoiEntry]
) -> HoopRoiManifest:
    return HoopRoiManifest(
        schema_version=manifest.schema_version,
        source_video=manifest.source_video,
        frame_width_px=manifest.frame_width_px,
        frame_height_px=manifest.frame_height_px,
        entries=sorted(entries, key=lambda e: (e.valid_from_sec, e.id)),
    )


def upsert_entry(manifest: HoopRoiManifest, entry: HoopRoiEntry) -> HoopRoiManifest:
    others = [item for item in manifest.entries if item.id != entry.id]
    return _with_entries(manifest, [*others, entry])


def remove_entry(manifest: HoopRoiManifest, entry_id: str) -> HoopRoiManifest:
    return _with_entries(
        manifest, [item for item in manifest.entries if item.id != entry_id]
    )


def load_hoop_rois(
    path: str | Path,
    source_video: SourceVideo,
    *,
    frame_width_px: int,
    frame_height_px: int,
) -> HoopRoiManifest:
    """Load and check identity, or start an empty manifest if none exists."""
    manifest_path = Path(path)
    if not manifest_path.exists():
        return HoopRoiManifest(
            source_video=source_video,
            frame_width_px=frame_width_px,
            frame_height_px=frame_height_px,
        )
    try:
        manifest = HoopRoiManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except (OSError, ValidationError) as exc:
        raise HoopRoiStorageError(
            f"Unable to load valid hoop ROIs from '{manifest_path}': {exc}"
        ) from exc
    _check_identity(manifest, source_video, frame_width_px, frame_height_px)
    return manifest


def _check_identity(
    manifest: HoopRoiManifest,
    source_video: SourceVideo,
    frame_width_px: int,
    frame_height_px: int,
) -> None:
    if manifest.source_video.id != source_video.id:
        raise HoopRoiStorageError("The hoop ROIs belong to a different source video.")
    if (manifest.frame_width_px, manifest.frame_height_px) != (
        frame_width_px,
        frame_height_px,
    ):
        raise HoopRoiStorageError("The hoop ROI frame size does not match the video.")


def save_hoop_rois_atomic(manifest: HoopRoiManifest, path: str | Path) -> Path:
    destination = Path(path)
    try:
        atomic_write_text(destination, manifest.model_dump_json(indent=2) + "\n")
    except OSError as exc:
        raise HoopRoiStorageError(
            f"Unable to save hoop ROIs to '{destination}': {exc}"
        ) from exc
    return destination


def import_hoop_rois_atomic(
    payload: bytes | str,
    source_video: SourceVideo,
    path: str | Path,
    *,
    frame_width_px: int,
    frame_height_px: int,
) -> HoopRoiManifest:
    try:
        manifest = HoopRoiManifest.model_validate_json(payload)
    except ValidationError as exc:
        raise HoopRoiStorageError(f"Imported hoop ROIs are invalid: {exc}") from exc
    _check_identity(manifest, source_video, frame_width_px, frame_height_px)
    save_hoop_rois_atomic(manifest, path)
    return manifest
