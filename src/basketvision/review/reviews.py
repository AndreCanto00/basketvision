"""``reviewed_events.json``: human corrections kept apart from predictions.

The predicted ``events.json`` is never modified. A review file is bound to one
exact ``events.json`` by SHA-256 and holds:

* **corrections** of predicted events (``event_id`` set): reviewed status
  (``made`` | ``missed`` | ``uncertain`` | ``not_a_shot``), optional corrected
  anchor time, note, reviewer, time;
* **additions** of shots the pipeline did not produce (``event_id`` null,
  ``added_id`` ``add_0001``…): status and time;
* optionally (schema 1.1, TASK 030) the **shooter**: with
  ``shooter_reviewed`` the reviewed team and number (each may be null:
  unknown) replace the predicted shooter.

:func:`effective_events` derives the reviewed view without touching the
originals; every row says whether it comes from the prediction unchanged,
corrected or added.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError, model_validator

from basketvision.annotation.schema import (
    ID_PATTERN,
    JERSEY_NUMBER_PATTERN,
    StrictModel,
)
from basketvision.errors import BasketVisionError
from basketvision.events.schema import EventsManifest
from basketvision.utils.files import atomic_write_text, sha256_file


class ReviewStorageError(BasketVisionError):
    """Raised when reviews cannot be loaded or saved safely."""


class ReviewedStatus(StrEnum):
    MADE = "made"
    MISSED = "missed"
    UNCERTAIN = "uncertain"
    NOT_A_SHOT = "not_a_shot"


class Review(StrictModel):
    event_id: str | None = None  # a predicted event, or None for an addition
    added_id: str | None = Field(default=None, pattern=r"^add_\d{4}$")
    original_status: str | None = None
    reviewed_status: ReviewedStatus
    anchor_sec: float | None = Field(default=None, ge=0)
    note: str = Field(default="", max_length=2000)
    reviewer: str = Field(min_length=1, max_length=200)
    reviewed_at_utc: str
    shooter_reviewed: bool = False
    shooter_team_id: str | None = Field(default=None, pattern=ID_PATTERN)
    shooter_number: str | None = Field(default=None, pattern=JERSEY_NUMBER_PATTERN)

    @model_validator(mode="after")
    def consistent(self) -> Review:
        if not self.shooter_reviewed and (
            self.shooter_team_id is not None or self.shooter_number is not None
        ):
            raise ValueError("a shooter team or number needs shooter_reviewed")
        if (self.event_id is None) == (self.added_id is None):
            raise ValueError("a review targets either a predicted event or an addition")
        if self.added_id is not None:
            if self.anchor_sec is None:
                raise ValueError("an added event needs its time (anchor_sec)")
            if self.reviewed_status is ReviewedStatus.NOT_A_SHOT:
                raise ValueError("an added event cannot be not_a_shot")
        return self

    @property
    def key(self) -> str:
        return self.event_id or self.added_id  # type: ignore[return-value]


class ReviewManifest(StrictModel):
    # 1.1 (TASK 030) adds the reviewed shooter; 1.0 files load unchanged.
    schema_version: Literal["1.0", "1.1"] = "1.1"
    events_path: str
    events_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    events_run_id: str
    reviews: list[Review] = Field(default_factory=list)

    @model_validator(mode="after")
    def unique(self) -> ReviewManifest:
        keys = [r.key for r in self.reviews]
        if len(keys) != len(set(keys)):
            raise ValueError("one review per event or addition")
        return self


def now_utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def load_events(path: str | Path) -> EventsManifest:
    try:
        return EventsManifest.model_validate_json(Path(path).read_text("utf-8"))
    except (OSError, ValidationError) as exc:
        raise ReviewStorageError(f"Unable to load events from '{path}': {exc}") from exc


def load_reviews(reviews_path: str | Path, events_path: str | Path) -> ReviewManifest:
    """Existing reviews for exactly this ``events.json``, or an empty set."""
    events_file = Path(events_path)
    events = load_events(events_file)
    sha = sha256_file(events_file)
    path = Path(reviews_path)
    if not path.exists():
        return ReviewManifest(
            events_path=events_file.as_posix(),
            events_sha256=sha,
            events_run_id=events.run.id,
        )
    try:
        manifest = ReviewManifest.model_validate_json(path.read_text("utf-8"))
    except (OSError, ValidationError) as exc:
        raise ReviewStorageError(
            f"Unable to load reviews from '{path}': {exc}"
        ) from exc
    if manifest.events_sha256 != sha:
        raise ReviewStorageError(
            "The reviews belong to a different version of events.json "
            "(SHA-256 mismatch); they are not applied silently."
        )
    known = {e.id for e in events.events}
    unknown = [
        r.event_id for r in manifest.reviews if r.event_id and r.event_id not in known
    ]
    if unknown:
        raise ReviewStorageError(f"Reviews refer to unknown events: {unknown}")
    return manifest


def save_reviews(manifest: ReviewManifest, path: str | Path) -> Path:
    destination = Path(path)
    try:
        atomic_write_text(destination, manifest.model_dump_json(indent=2) + "\n")
    except OSError as exc:
        raise ReviewStorageError(
            f"Unable to save reviews to '{destination}': {exc}"
        ) from exc
    return destination


def upsert_review(manifest: ReviewManifest, review: Review) -> ReviewManifest:
    others = [r for r in manifest.reviews if r.key != review.key]
    return manifest.model_copy(update={"reviews": [*others, review]})


def remove_review(manifest: ReviewManifest, key: str) -> ReviewManifest:
    return manifest.model_copy(
        update={"reviews": [r for r in manifest.reviews if r.key != key]}
    )


def next_added_id(manifest: ReviewManifest) -> str:
    used = {r.added_id for r in manifest.reviews if r.added_id}
    index = 1
    while f"add_{index:04d}" in used:
        index += 1
    return f"add_{index:04d}"


def shooter_label(team_id: str | None, number: str | None) -> str | None:
    """``team_a#6``, ``team_a#?`` or ``?#6``; None when nothing is known."""
    if team_id is None and number is None:
        return None
    return f"{team_id or '?'}#{number or '?'}"


def effective_events(
    events: EventsManifest, reviews: ReviewManifest
) -> list[dict[str, Any]]:
    """Reviewed view of the events, ordered by time; originals untouched."""
    by_key = {r.key: r for r in reviews.reviews}
    rows = []
    for event in events.events:
        review = by_key.get(event.id)
        predicted_shooter = (
            None
            if event.shooter is None
            else shooter_label(event.shooter.team_id, event.shooter.jersey_number)
        )
        shooter_fixed = review is not None and review.shooter_reviewed
        rows.append(
            {
                "key": event.id,
                "origin": "prediction" if review is None else "corrected",
                "predicted_status": event.status.value,
                "status": event.status.value
                if review is None
                else review.reviewed_status.value,
                "anchor_sec": event.anchor_sec
                if review is None or review.anchor_sec is None
                else review.anchor_sec,
                "predicted_anchor_sec": event.anchor_sec,
                "note": "" if review is None else review.note,
                "predicted_shooter": predicted_shooter,
                "shooter": shooter_label(review.shooter_team_id, review.shooter_number)
                if shooter_fixed and review is not None
                else predicted_shooter,
                "shooter_team_id": review.shooter_team_id
                if shooter_fixed and review is not None
                else event.team_id,
                "shooter_origin": "corrected" if shooter_fixed else "prediction",
            }
        )
    for review in reviews.reviews:
        if review.added_id is not None:
            rows.append(
                {
                    "key": review.added_id,
                    "origin": "added",
                    "predicted_status": None,
                    "status": review.reviewed_status.value,
                    "anchor_sec": review.anchor_sec,
                    "predicted_anchor_sec": None,
                    "note": review.note,
                    "predicted_shooter": None,
                    "shooter": shooter_label(
                        review.shooter_team_id, review.shooter_number
                    ),
                    "shooter_team_id": review.shooter_team_id,
                    "shooter_origin": "corrected" if review.shooter_reviewed else None,
                }
            )
    return sorted(rows, key=lambda r: (r["anchor_sec"], r["key"]))


def made_by_team(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Made baskets per shooter team in the reviewed view (counts, not
    points); ``unknown`` when the shooter's team is null."""
    counts: dict[str, int] = {}
    for row in rows:
        if row["status"] == ReviewedStatus.MADE.value:
            key = row["shooter_team_id"] or "unknown"
            counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))
