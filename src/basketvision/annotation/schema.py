"""Validated contracts for segment selection and manual ground truth."""

from __future__ import annotations

from enum import StrEnum
from itertools import pairwise
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)


def resolve_anchor_sec(
    rim_crossing_sec: float | None,
    declared_reference_sec: float | None,
) -> float:
    """Prefer an observed basket passage, otherwise require a declared anchor."""
    if rim_crossing_sec is not None:
        return rim_crossing_sec
    if declared_reference_sec is not None:
        return declared_reference_sec
    raise ValueError(
        "Indica il passaggio nel canestro oppure un momento principale vicino al ferro."
    )


STANDARD_MIN_SEGMENT_DURATION_SEC = 120.0
PILOT_MIN_SEGMENT_DURATION_SEC = 60.0
MAX_SEGMENT_DURATION_SEC = 300.0

ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
# Jersey numbers are text: "0" and "00" are different numbers.
JERSEY_NUMBER_PATTERN = r"^[0-9]{1,2}$"

# Ground truth 1.1 adds the shooter fields (teams/players extension, D033);
# 1.0 files stay readable and are written back without them.
GROUND_TRUTH_LATEST_VERSION = "1.1"
SHOOTER_FIELDS = ("shooter_reviewed", "shooter_team_id", "shooter_jersey_number")


class Difficulty(StrEnum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class SelectionMode(StrEnum):
    STANDARD = "standard"
    SHORT_VIDEO_PILOT = "short_video_pilot"


class EventLabel(StrEnum):
    MADE = "made"
    MISSED = "missed"
    UNCERTAIN = "uncertain"


class Observability(StrEnum):
    EVALUABLE = "evaluable"
    NOT_EVALUABLE = "not_evaluable"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class SourceVideo(StrictModel):
    id: str = Field(min_length=1)
    path: str = Field(min_length=1)
    duration_sec: float = Field(gt=0)


class Segment(StrictModel):
    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    start_sec: float = Field(ge=0)
    end_sec: float = Field(gt=0)
    difficulty: Difficulty
    notes: str = Field(default="", max_length=2000)


class SegmentManifest(StrictModel):
    schema_version: str = Field(default="1.1", pattern=r"^1\.1$")
    selection_mode: SelectionMode = SelectionMode.STANDARD
    source_video: SourceVideo
    segments: list[Segment] = Field(default_factory=list, max_length=3)

    @model_validator(mode="after")
    def validate_segments(self) -> SegmentManifest:
        if (
            self.selection_mode is SelectionMode.SHORT_VIDEO_PILOT
            and len(self.segments) > 1
        ):
            raise ValueError("short-video pilot mode accepts exactly one segment")

        ids = [segment.id for segment in self.segments]
        if len(ids) != len(set(ids)):
            raise ValueError("segment IDs must be unique")

        difficulties = [segment.difficulty for segment in self.segments]
        if len(difficulties) != len(set(difficulties)):
            raise ValueError("each difficulty may be selected only once")

        ordered = sorted(self.segments, key=lambda item: (item.start_sec, item.end_sec))
        for segment in ordered:
            duration = segment.end_sec - segment.start_sec
            minimum_duration = self.minimum_segment_duration_sec
            if duration < minimum_duration:
                raise ValueError(
                    "segment duration must be at least "
                    f"{minimum_duration:g} seconds in {self.selection_mode.value} mode"
                )
            if duration > MAX_SEGMENT_DURATION_SEC:
                raise ValueError(
                    "segment duration must be at most "
                    f"{MAX_SEGMENT_DURATION_SEC:g} seconds"
                )
            if segment.end_sec > self.source_video.duration_sec:
                raise ValueError(
                    f"segment '{segment.id}' ends after the source duration"
                )
        for previous, current in pairwise(ordered):
            if current.start_sec < previous.end_sec:
                raise ValueError(f"segments '{previous.id}' and '{current.id}' overlap")
        return self

    @property
    def is_complete(self) -> bool:
        if self.selection_mode is SelectionMode.SHORT_VIDEO_PILOT:
            return len(self.segments) == 1
        return {segment.difficulty for segment in self.segments} == set(Difficulty)

    @property
    def missing_difficulties(self) -> list[Difficulty]:
        if self.selection_mode is SelectionMode.SHORT_VIDEO_PILOT:
            return []
        present = {segment.difficulty for segment in self.segments}
        return [difficulty for difficulty in Difficulty if difficulty not in present]

    @property
    def required_segment_count(self) -> int:
        if self.selection_mode is SelectionMode.SHORT_VIDEO_PILOT:
            return 1
        return len(Difficulty)

    @property
    def minimum_segment_duration_sec(self) -> float:
        if self.selection_mode is SelectionMode.SHORT_VIDEO_PILOT:
            return PILOT_MIN_SEGMENT_DURATION_SEC
        return STANDARD_MIN_SEGMENT_DURATION_SEC


class GroundTruthAnnotation(StrictModel):
    event_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    segment_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    label: EventLabel
    shot_release_sec: float | None = Field(default=None, ge=0)
    rim_crossing_sec: float | None = Field(default=None, ge=0)
    anchor_sec: float = Field(ge=0)
    annotator: str = Field(min_length=1, max_length=200)
    notes: str = Field(default="", max_length=4000)
    reviewed: bool = False
    observability: Observability = Observability.EVALUABLE
    # Schema 1.1. ``shooter_reviewed`` false: the shooter is not annotated yet
    # and both values are null. True: the annotator looked for the shooter;
    # a null value then means "not observable".
    shooter_reviewed: bool = False
    shooter_team_id: str | None = Field(default=None, pattern=ID_PATTERN)
    shooter_jersey_number: str | None = Field(
        default=None, pattern=JERSEY_NUMBER_PATTERN
    )

    @model_validator(mode="after")
    def validate_annotation_semantics(self) -> GroundTruthAnnotation:
        if not self.shooter_reviewed and (
            self.shooter_team_id is not None or self.shooter_jersey_number is not None
        ):
            raise ValueError(
                "shooter team or number requires shooter_reviewed to be true"
            )
        if (
            self.shot_release_sec is not None
            and self.rim_crossing_sec is not None
            and self.shot_release_sec > self.rim_crossing_sec
        ):
            raise ValueError("shot release cannot occur after rim crossing")
        if self.label is EventLabel.UNCERTAIN and not self.notes.strip():
            raise ValueError("uncertain annotations require explanatory notes")
        if (
            self.observability is Observability.NOT_EVALUABLE
            and self.label is not EventLabel.UNCERTAIN
        ):
            raise ValueError("non-evaluable annotations must be uncertain")
        if self.observability is Observability.NOT_EVALUABLE and not self.notes.strip():
            raise ValueError("non-evaluable scenes require explanatory notes")
        return self


class SegmentReview(StrictModel):
    segment_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    reviewer: str = Field(min_length=1, max_length=200)
    completed: bool = False
    notes: str = Field(default="", max_length=4000)


class GroundTruthManifest(StrictModel):
    schema_version: str = Field(
        default=GROUND_TRUTH_LATEST_VERSION, pattern=r"^1\.[01]$"
    )
    selection_mode: SelectionMode
    source_video: SourceVideo
    segments: list[Segment] = Field(min_length=1, max_length=3)
    annotations: list[GroundTruthAnnotation] = Field(default_factory=list)
    segment_reviews: list[SegmentReview] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_ground_truth(self) -> GroundTruthManifest:
        segment_by_id = {segment.id: segment for segment in self.segments}
        if len(segment_by_id) != len(self.segments):
            raise ValueError("ground-truth segment IDs must be unique")
        for segment in self.segments:
            if segment.end_sec > self.source_video.duration_sec:
                raise ValueError(
                    f"ground-truth segment '{segment.id}' exceeds source bounds"
                )

        event_ids = [annotation.event_id for annotation in self.annotations]
        if len(event_ids) != len(set(event_ids)):
            raise ValueError("ground-truth event IDs must be unique")
        for annotation in self.annotations:
            segment = segment_by_id.get(annotation.segment_id)
            if segment is None:
                raise ValueError(
                    f"annotation '{annotation.event_id}' references an unknown segment"
                )
            timestamps = (
                annotation.anchor_sec,
                annotation.shot_release_sec,
                annotation.rim_crossing_sec,
            )
            if any(
                timestamp is not None
                and not segment.start_sec <= timestamp <= segment.end_sec
                for timestamp in timestamps
            ):
                raise ValueError(
                    f"annotation '{annotation.event_id}' lies outside segment bounds"
                )

        review_ids = [review.segment_id for review in self.segment_reviews]
        if len(review_ids) != len(set(review_ids)):
            raise ValueError("each segment may have only one completion review")
        unknown_reviews = set(review_ids) - set(segment_by_id)
        if unknown_reviews:
            raise ValueError("segment review references an unknown segment")
        if self.schema_version == "1.0" and any(
            annotation.shooter_reviewed for annotation in self.annotations
        ):
            raise ValueError(
                "shooter annotations need ground-truth schema 1.1; "
                "upgrade the manifest first"
            )
        return self

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        if self.schema_version == "1.0":
            # Keep 1.0 files byte-compatible with readers that predate 1.1.
            for annotation in data.get("annotations", []):
                for field in SHOOTER_FIELDS:
                    annotation.pop(field, None)
        return data

    def upgraded(self) -> GroundTruthManifest:
        """The same content declared as the latest schema version."""
        return self.model_copy(update={"schema_version": GROUND_TRUTH_LATEST_VERSION})

    @property
    def is_complete(self) -> bool:
        completed_segments = {
            review.segment_id for review in self.segment_reviews if review.completed
        }
        return completed_segments == {segment.id for segment in self.segments} and all(
            annotation.reviewed for annotation in self.annotations
        )

    @property
    def pending_segment_ids(self) -> list[str]:
        completed_segments = {
            review.segment_id for review in self.segment_reviews if review.completed
        }
        return [
            segment.id
            for segment in self.segments
            if segment.id not in completed_segments
        ]
