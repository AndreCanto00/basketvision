from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from basketvision.events.schema import EventsManifest
from basketvision.review.reviews import (
    Review,
    ReviewStorageError,
    effective_events,
    load_reviews,
    next_added_id,
    remove_review,
    save_reviews,
    upsert_review,
)
from basketvision.utils.files import sha256_file


def _event(event_id: str, status: str, anchor: float) -> dict:
    made = status == "made"
    return {
        "id": event_id, "status": status, "segment_id": "s", "candidate_id": "c",
        "rim_crossing_sec": anchor if made else None, "anchor_sec": anchor,
        "anchor_type": (
            "observed_rim_crossing" if made else "closest_observed_rim_approach"
        ),
        "event_score": None if status == "uncertain" else 0.8, "reasons": ["r"],
        "evidence": [], "provenance": [{"stage": "t"}],
        "clip": {"start_sec": anchor - 5, "end_sec": anchor + 2},
        "review_reason": "why" if status == "uncertain" else None,
    }  # fmt: skip


SHOOTER = {
    "track_id": 7, "team_id": "team_a", "jersey_number": "6", "method": "m",
    "evidence_frames": [
        {"decode_index": 10, "source_time_sec": 18.9, "player_box_xyxy": [0, 0, 5, 9]}
    ],
    "provenance": [{"stage": "shooter_attribution"}],
}  # fmt: skip


def write_events(path: Path, shooters: bool = False) -> Path:
    events = [_event("ev_0001", "made", 19.5), _event("ev_0002", "uncertain", 44.0)]
    if shooters:
        events[0] |= {"shooter": SHOOTER, "team_id": "team_a",
                      "player_id": "team_a#6"}  # fmt: skip
    manifest = EventsManifest.model_validate(
        {
            "schema_version": "1.1" if shooters else "1.0",
            "source_video": {"id": "v", "path": "v.mp4", "duration_sec": 100},
            "run": {
                "id": "run_x",
                "created_at_utc": "now",
                "config_snapshot": "c.yaml",
                "inputs": [{"path": "s.json", "sha256": "f" * 64}],
            },
            "events": events,
        }
    )
    path.write_text(manifest.model_dump_json())
    return path


def _review(**values) -> Review:
    return Review(reviewer="me", reviewed_at_utc="now", **values)


def test_roundtrip_upsert_remove_and_original_untouched(tmp_path: Path) -> None:
    events = write_events(tmp_path / "events.json")
    before = sha256_file(events)
    reviews_path = tmp_path / "reviewed_events.json"
    manifest = load_reviews(reviews_path, events)
    assert manifest.reviews == [] and manifest.events_run_id == "run_x"

    manifest = upsert_review(
        manifest,
        _review(
            event_id="ev_0002", original_status="uncertain", reviewed_status="missed"
        ),
    )
    manifest = upsert_review(
        manifest,
        _review(event_id="ev_0002", original_status="uncertain", reviewed_status="made",
                anchor_sec=44.3),
    )  # fmt: skip
    added = _review(
        added_id=next_added_id(manifest), reviewed_status="made", anchor_sec=70.0
    )
    manifest = upsert_review(manifest, added)
    save_reviews(manifest, reviews_path)

    loaded = load_reviews(reviews_path, events)
    assert [r.key for r in loaded.reviews] == ["ev_0002", "add_0001"]
    assert loaded.reviews[0].reviewed_status.value == "made"  # replaced, not duplicated
    assert next_added_id(loaded) == "add_0002"
    assert sha256_file(events) == before  # predictions never modified
    assert [r.key for r in remove_review(loaded, "ev_0002").reviews] == ["add_0001"]


def test_effective_view_marks_origin(tmp_path: Path) -> None:
    events_path = write_events(tmp_path / "events.json")
    manifest = load_reviews(tmp_path / "r.json", events_path)
    manifest = upsert_review(
        manifest,
        _review(event_id="ev_0002", original_status="uncertain",
                reviewed_status="not_a_shot", note="pass"),
    )  # fmt: skip
    manifest = upsert_review(
        manifest, _review(added_id="add_0001", reviewed_status="made", anchor_sec=5.0)
    )
    from basketvision.review.reviews import load_events

    rows = effective_events(load_events(events_path), manifest)
    assert [(r["key"], r["origin"], r["status"]) for r in rows] == [
        ("add_0001", "added", "made"),
        ("ev_0001", "prediction", "made"),
        ("ev_0002", "corrected", "not_a_shot"),
    ]
    assert rows[2]["predicted_status"] == "uncertain" and rows[2]["anchor_sec"] == 44.0


def test_reviews_of_another_events_version_are_refused(tmp_path: Path) -> None:
    events = write_events(tmp_path / "events.json")
    path = tmp_path / "r.json"
    manifest = upsert_review(
        load_reviews(path, events),
        _review(event_id="ev_0001", original_status="made", reviewed_status="missed"),
    )
    save_reviews(manifest, path)
    events.write_text(events.read_text() + " ")  # a different events.json
    with pytest.raises(ReviewStorageError, match="SHA-256"):
        load_reviews(path, events)


def test_review_validation() -> None:
    with pytest.raises(ValidationError, match="either"):
        _review(reviewed_status="made")
    with pytest.raises(ValidationError, match="either"):
        _review(event_id="ev_0001", added_id="add_0001", reviewed_status="made")
    with pytest.raises(ValidationError, match="time"):
        _review(added_id="add_0001", reviewed_status="made")
    with pytest.raises(ValidationError, match="not_a_shot"):
        _review(added_id="add_0001", reviewed_status="not_a_shot", anchor_sec=3.0)


def test_reviewed_shooter_replaces_the_prediction(tmp_path: Path) -> None:
    from basketvision.review.reviews import effective_events, made_by_team

    events = write_events(tmp_path / "events.json", shooters=True)
    manifest = load_reviews(tmp_path / "reviewed_events.json", events)
    loaded = EventsManifest.model_validate_json(events.read_text())
    rows = effective_events(loaded, manifest)
    assert rows[0]["shooter"] == rows[0]["predicted_shooter"] == "team_a#6"
    assert made_by_team(rows) == {"team_a": 1}
    manifest = upsert_review(
        manifest,
        _review(event_id="ev_0001", original_status="made", reviewed_status="made",
                shooter_reviewed=True, shooter_team_id="team_b"),
    )  # fmt: skip
    rows = effective_events(loaded, manifest)
    assert rows[0]["shooter"] == "team_b#?" and rows[0]["shooter_origin"] == "corrected"
    assert made_by_team(rows) == {"team_b": 1}
    with pytest.raises(ValidationError):  # a shooter value needs the flag
        _review(event_id="ev_0001", reviewed_status="made", shooter_number="6")
