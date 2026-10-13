from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from basketvision.annotation.roster import RosterManifest
from basketvision.annotation.schema import SourceVideo
from basketvision.annotation.teams import (
    LabelsReview,
    ShooterDraftManifest,
    TeamCropManifest,
    TeamLabelStorageError,
    allowed_crop_labels,
    check_against_roster,
    load_shooter_drafts,
    load_team_crops,
    review_crops,
    save_atomic,
    set_review,
)
from basketvision.players.crops import evenly_spaced, sample_boxes

SOURCE = SourceVideo(id="v", path="v.mp4", duration_sec=100.0)
ROSTER = RosterManifest.model_validate(
    {
        "source_video": SOURCE.model_dump(),
        "teams": [
            {"team_id": "team_a", "name": "Squadra A", "jersey_colors": "bianca"},
            {"team_id": "team_b", "name": "Squadra B", "jersey_colors": "blu"},
        ],
    }
)


def _crop(index: int, **values) -> dict:
    return {
        "crop_id": f"crop_{index:04d}",
        "image": f"crops/crop_{index:04d}.jpg",
        "decode_index": index,
        "source_time_sec": float(index),
        "sample_set": "whole_video_1fps",
        "box_xyxy": [0, 0, 10, 30],
        "detector_class": "player",
        "detection_confidence": 0.9,
    } | values


def _manifest(*crops: dict) -> TeamCropManifest:
    return TeamCropManifest.model_validate(
        {
            "source_video": SOURCE.model_dump(),
            "sampling": {
                "probe_path": "p.json",
                "probe_sha256": "a" * 64,
                "method": "m",
                "classes": ["player"],
                "min_confidence": 0.3,
                "per_set": {"whole_video_1fps": len(crops)},
                "margin": 0.05,
            },
            "crops": list(crops),
        }
    )


def test_review_keeps_drafts_and_marks_reviewed() -> None:
    manifest = _manifest(
        _crop(1, draft_label="team_a", draft_annotator="claude"), _crop(2)
    )
    updated = review_crops(manifest, {"crop_0001": "team_b"}, "user")
    first, second = updated.crops
    assert (first.draft_label, first.label, first.reviewed) == (
        "team_a",
        "team_b",
        True,
    )
    assert first.annotator == "user" and not second.reviewed
    with pytest.raises(ValueError, match="unknown crops"):
        review_crops(manifest, {"crop_0009": "team_a"}, "user")
    with pytest.raises(ValidationError):
        review_crops(manifest, {"crop_0001": "team_a"}, "")


@pytest.mark.parametrize(
    "values",
    [
        {"draft_label": "team_a"},  # draft without its author
        {"label": "team_a", "annotator": "u"},  # label without review
        {"reviewed": True},  # review without a label
        {"label": "bad label", "annotator": "u", "reviewed": True},
    ],
)
def test_crop_validation(values: dict) -> None:
    with pytest.raises(ValidationError):
        _manifest(_crop(1, **values))


def test_review_completion_needs_every_crop() -> None:
    manifest = _manifest(_crop(1), _crop(2))
    with pytest.raises(ValidationError, match="every crop"):
        set_review(manifest, LabelsReview(reviewer="u", completed=True))
    done = review_crops(manifest, {"crop_0001": "referee", "crop_0002": "other"}, "u")
    assert not done.is_complete
    assert set_review(done, LabelsReview(reviewer="u", completed=True)).is_complete


def test_labels_and_drafts_checked_against_roster() -> None:
    assert allowed_crop_labels(ROSTER) == [
        "team_a",
        "team_b",
        "referee",
        "other",
        "not_evaluable",
    ]
    manifest = _manifest(
        _crop(1, draft_label="team_c", draft_annotator="claude"),
        _crop(2, draft_label="not_evaluable", draft_annotator="claude"),
    )
    drafts = ShooterDraftManifest.model_validate(
        {
            "source_video": SOURCE.model_dump(),
            "annotator": "claude",
            "method": "visual",
            "drafts": [
                {"event_id": "e1", "team_id": "team_a", "jersey_number": "0",
                 "notes": "n"},
                {"event_id": "e2", "team_id": "team_x", "notes": "n"},
            ],
        }
    )  # fmt: skip
    problems = check_against_roster(ROSTER, crops=manifest, drafts=drafts)
    assert len(problems) == 2
    assert "crop_0001" in problems[0] and "e2" in problems[1]
    assert drafts.draft("e1").jersey_number == "0" and drafts.draft("e9") is None
    clashing = ROSTER.model_copy(
        update={"teams": [ROSTER.teams[0].model_copy(update={"team_id": "other"})]}
    )
    with pytest.raises(ValueError, match="clash"):
        allowed_crop_labels(clashing)


def test_storage_round_trip_and_source_check(tmp_path: Path) -> None:
    path = tmp_path / "labels.json"
    manifest = _manifest(_crop(1))
    save_atomic(manifest, path)
    assert load_team_crops(path, SOURCE) == manifest
    other = SourceVideo(id="w", path="w.mp4", duration_sec=100.0)
    with pytest.raises(TeamLabelStorageError, match="different source"):
        load_team_crops(path, other)
    assert load_shooter_drafts(tmp_path / "missing.json", SOURCE) is None


def test_sample_boxes_splits_sets_and_spreads_over_time() -> None:
    records = []
    for i in range(20):
        sets = ["whole_video_1fps"] if i < 10 else ["shot_windows"]
        if i == 5:
            sets = ["whole_video_1fps", "shot_windows"]
        records.append(
            {
                "decode_index": i,
                "source_time_sec": float(i),
                "sets": sets,
                "detections": [
                    {"class_name": "player", "detection_confidence": 0.9,
                     "bbox_xyxy": [0, 0, 5, 5]},
                    {"class_name": "number", "detection_confidence": 0.9,
                     "bbox_xyxy": [0, 0, 1, 1]},
                    {"class_name": "referee", "detection_confidence": 0.1,
                     "bbox_xyxy": [0, 0, 5, 5]},
                ],
            }
        )  # fmt: skip
    chosen = sample_boxes(
        records, count=6, classes=["player", "referee"], min_confidence=0.3
    )
    assert [c["sample_set"] for c in chosen].count("whole_video_1fps") == 3
    assert [c["source_time_sec"] for c in chosen] == [0, 3, 6, 10, 13, 16]
    assert all(c["detection"]["class_name"] == "player" for c in chosen)
    assert evenly_spaced([1, 2], 5) == [1, 2] and evenly_spaced([1], 0) == []
