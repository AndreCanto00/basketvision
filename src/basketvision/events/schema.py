"""Pydantic contract of ``events.json`` (TASK 015, spec §4).

All times are seconds from the start of the source MP4 (PTS timeline, never
``frame_index / nominal_fps``). ``shot_release_sec`` and ``rim_crossing_sec``
are ``null`` unless observed; ``anchor_sec`` always exists and
``anchor_type`` declares where it comes from. ``event_score`` is a heuristic,
never a probability. ``points`` is always ``null``.

Schema 1.1 (teams/players extension, D033) adds a nullable ``shooter`` per
event; top-level ``team_id`` / ``player_id`` mirror it. Schema 1.0 files stay
readable: they have no shooter, null team/player, and are written back
without the ``shooter`` key.
"""

from __future__ import annotations

from enum import StrEnum
from itertools import pairwise
from typing import Any, Literal

from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from basketvision.annotation.roster import player_id_for
from basketvision.annotation.schema import (
    ID_PATTERN,
    JERSEY_NUMBER_PATTERN,
    SourceVideo,
    StrictModel,
)


class EventStatus(StrEnum):
    MADE = "made"
    MISSED = "missed"
    UNCERTAIN = "uncertain"


class AnchorType(StrEnum):
    # The ball was observed crossing the rim height through the rim.
    OBSERVED_RIM_CROSSING = "observed_rim_crossing"
    # Closest observed (not interpolated) ball position to the rim.
    CLOSEST_OBSERVED_RIM_APPROACH = "closest_observed_rim_approach"
    # Closest ball–rim distance of the candidate window, which may come from an
    # interpolated ball position (TASK 012); used only without observations.
    CANDIDATE_CLOSEST_APPROACH = "candidate_closest_approach"


Box = tuple[int, int, int, int]


class FrameRef(StrictModel):
    decode_index: int = Field(ge=0)
    source_time_sec: float = Field(ge=0)


class Evidence(StrictModel):
    kind: Literal["ball_rim_trajectory"]
    start_sec: float = Field(ge=0)
    end_sec: float = Field(ge=0)
    # Observed ball boxes only, with the hoop box of the same frame (or null).
    frame_refs: list[FrameRef]
    ball_boxes_xyxy: list[Box]
    rim_boxes_xyxy: list[Box | None]
    ball_tracks_file: str
    ball_tracks_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    debug_clip: str | None = None

    @model_validator(mode="after")
    def consistent(self) -> Evidence:
        if self.end_sec < self.start_sec:
            raise ValueError("evidence end_sec precedes start_sec")
        if (
            not len(self.frame_refs)
            == len(self.ball_boxes_xyxy)
            == len(self.rim_boxes_xyxy)
        ):
            raise ValueError("frame_refs and boxes must have the same length")
        for ref in self.frame_refs:
            if not self.start_sec - 1e-6 <= ref.source_time_sec <= self.end_sec + 1e-6:
                raise ValueError("evidence frame outside its interval")
        return self


class Provenance(StrictModel):
    stage: str = Field(min_length=1)
    file: str | None = None
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    model_key: str | None = None
    variant: str | None = None
    revision: str | None = None
    weights_sha256: str | None = None
    device: str | None = None


class Clip(StrictModel):
    start_sec: float = Field(ge=0)
    end_sec: float = Field(gt=0)

    @model_validator(mode="after")
    def ordered(self) -> Clip:
        if self.end_sec <= self.start_sec:
            raise ValueError("clip end_sec must follow start_sec")
        return self


class ShooterFrame(StrictModel):
    """A frame showing the chosen shooter's player box (source pixels)."""

    decode_index: int = Field(ge=0)
    source_time_sec: float = Field(ge=0)
    player_box_xyxy: Box


class Shooter(StrictModel):
    """Who took the shot, as far as it was observed (schema 1.1).

    Each value is null unless observed with evidence; scores are heuristics
    in [0, 1], never calibrated probabilities. The name can only come from the
    user's roster for the same team and number.
    """

    track_id: int | None = Field(default=None, ge=1)
    team_id: str | None = Field(default=None, pattern=ID_PATTERN)
    jersey_number: str | None = Field(default=None, pattern=JERSEY_NUMBER_PATTERN)
    player_name: str | None = Field(default=None, min_length=1, max_length=200)
    method: str = Field(min_length=1)
    attribution_score: float | None = Field(default=None, ge=0, le=1)
    team_score: float | None = Field(default=None, ge=0, le=1)
    jersey_score: float | None = Field(default=None, ge=0, le=1)
    score_is_calibrated_probability: Literal[False] = False
    evidence_frames: list[ShooterFrame] = Field(min_length=1)
    provenance: list[Provenance] = Field(min_length=1)

    @model_validator(mode="after")
    def consistent(self) -> Shooter:
        if (self.track_id, self.team_id, self.jersey_number) == (None, None, None):
            raise ValueError(
                "a shooter needs a track, a team or a number; use shooter null"
            )
        if self.player_name is not None and (
            self.team_id is None or self.jersey_number is None
        ):
            raise ValueError("a player name needs both team_id and jersey_number")
        for score, value in (
            ("team_score", self.team_id),
            ("jersey_score", self.jersey_number),
        ):
            if getattr(self, score) is not None and value is None:
                raise ValueError(f"{score} without the value it scores")
        return self

    @property
    def player_id(self) -> str | None:
        return player_id_for(self.team_id, self.jersey_number)


class Event(StrictModel):
    id: str = Field(pattern=r"^ev_\d{4,}$")
    status: EventStatus
    segment_id: str
    candidate_id: str
    merged_candidate_ids: list[str] = Field(default_factory=list)
    shot_release_sec: float | None = Field(default=None, ge=0)
    rim_crossing_sec: float | None = Field(default=None, ge=0)
    anchor_sec: float = Field(ge=0)
    anchor_type: AnchorType
    team_id: str | None = Field(default=None, pattern=ID_PATTERN)
    player_id: str | None = None
    points: None = None
    event_score: float | None = Field(default=None, ge=0, le=1)
    score_is_calibrated_probability: Literal[False] = False
    reasons: list[str] = Field(min_length=1)
    evidence: list[Evidence]
    provenance: list[Provenance] = Field(min_length=1)
    clip: Clip
    review_reason: str | None = None
    shooter: Shooter | None = None

    @model_validator(mode="after")
    def consistent(self) -> Event:
        expected_team = None if self.shooter is None else self.shooter.team_id
        expected_player = None if self.shooter is None else self.shooter.player_id
        if (self.team_id, self.player_id) != (expected_team, expected_player):
            raise ValueError(
                "team_id and player_id must mirror the shooter "
                f"({expected_team!r}, {expected_player!r})"
            )
        if self.status is EventStatus.UNCERTAIN:
            if not self.review_reason or not self.review_reason.strip():
                raise ValueError("an uncertain event needs a readable review_reason")
        elif self.review_reason is not None:
            raise ValueError("only uncertain events carry a review_reason")
        if self.anchor_type is AnchorType.OBSERVED_RIM_CROSSING:
            if (
                self.rim_crossing_sec is None
                or abs(self.anchor_sec - self.rim_crossing_sec) > 1e-6
            ):
                raise ValueError(
                    "an observed_rim_crossing anchor must equal rim_crossing_sec"
                )
        if self.rim_crossing_sec is not None and self.status is EventStatus.MISSED:
            raise ValueError("a missed shot has no rim crossing through the rim")
        if (
            self.shot_release_sec is not None
            and self.rim_crossing_sec is not None
            and self.shot_release_sec > self.rim_crossing_sec
        ):
            raise ValueError("shot_release_sec cannot follow rim_crossing_sec")
        if not self.clip.start_sec <= self.anchor_sec <= self.clip.end_sec:
            raise ValueError("the clip must contain anchor_sec")
        return self


class RunInput(StrictModel):
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class RunInfo(StrictModel):
    id: str = Field(min_length=1)
    created_at_utc: str
    config_snapshot: str
    inputs: list[RunInput] = Field(min_length=1)


class EventsManifest(StrictModel):
    # The fusion stage still writes 1.0 until shooters are produced (TASK 030).
    schema_version: Literal["1.0", "1.1"] = "1.0"
    source_video: SourceVideo
    run: RunInfo
    events: list[Event]

    @model_validator(mode="after")
    def consistent(self) -> EventsManifest:
        ids = [e.id for e in self.events]
        if len(ids) != len(set(ids)):
            raise ValueError("event IDs must be unique")
        if any(b.anchor_sec < a.anchor_sec for a, b in pairwise(self.events)):
            raise ValueError("events must be ordered by anchor_sec")
        duration = self.source_video.duration_sec + 1e-6
        for event in self.events:
            times = [event.anchor_sec, event.clip.end_sec]
            times += [
                t
                for t in (event.shot_release_sec, event.rim_crossing_sec)
                if t is not None
            ]
            if max(times) > duration:
                raise ValueError(f"event '{event.id}' extends past the source video")
            if self.schema_version == "1.0" and event.shooter is not None:
                raise ValueError("shooters need events schema 1.1")
        return self

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data = handler(self)
        if self.schema_version == "1.0":
            # Keep 1.0 files byte-identical to those written before 1.1.
            for event in data.get("events", []):
                event.pop("shooter", None)
        return data
