from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from basketvision.annotation.schema import (
    Difficulty,
    EventLabel,
    GroundTruthAnnotation,
    GroundTruthManifest,
    Observability,
    Segment,
    SegmentManifest,
    SegmentReview,
    SelectionMode,
    SourceVideo,
    resolve_anchor_sec,
)
from basketvision.annotation.storage import (
    GroundTruthStorageError,
    import_ground_truth_atomic,
    load_ground_truth,
    remove_annotation,
    save_ground_truth_atomic,
    upsert_annotation,
    upsert_segment_review,
)


@pytest.fixture
def selection() -> SegmentManifest:
    return SegmentManifest(
        selection_mode=SelectionMode.SHORT_VIDEO_PILOT,
        source_video=SourceVideo(
            id="source123",
            path="data/raw/game.mp4",
            duration_sec=175.0,
        ),
        segments=[
            Segment(
                id="segment_01",
                start_sec=4.0,
                end_sec=64.0,
                difficulty=Difficulty.EASY,
                notes="",
            )
        ],
    )


def _annotation(
    *,
    event_id: str = "event_0001",
    label: EventLabel = EventLabel.MADE,
    anchor_sec: float = 20.0,
    notes: str = "",
    reviewed: bool = False,
    observability: Observability = Observability.EVALUABLE,
) -> GroundTruthAnnotation:
    return GroundTruthAnnotation(
        event_id=event_id,
        segment_id="segment_01",
        label=label,
        shot_release_sec=18.5,
        rim_crossing_sec=20.0 if label is EventLabel.MADE else None,
        anchor_sec=anchor_sec,
        annotator="tester",
        notes=notes,
        reviewed=reviewed,
        observability=observability,
    )


def test_ground_truth_preserves_unknown_timestamps_as_null(
    selection: SegmentManifest,
) -> None:
    annotation = GroundTruthAnnotation(
        event_id="event_0001",
        segment_id="segment_01",
        label=EventLabel.MISSED,
        shot_release_sec=None,
        rim_crossing_sec=None,
        anchor_sec=25.0,
        annotator="tester",
        reviewed=True,
    )
    ground_truth = GroundTruthManifest(
        selection_mode=selection.selection_mode,
        source_video=selection.source_video,
        segments=selection.segments,
        annotations=[annotation],
    )

    serialized = ground_truth.model_dump(mode="json")
    assert serialized["annotations"][0]["shot_release_sec"] is None
    assert serialized["annotations"][0]["rim_crossing_sec"] is None


def test_anchor_prefers_observed_crossing_or_declared_reference() -> None:
    assert resolve_anchor_sec(12.5, 11.0) == 12.5
    assert resolve_anchor_sec(None, 11.0) == 11.0
    with pytest.raises(ValueError, match="momento principale"):
        resolve_anchor_sec(None, None)


def test_rejects_release_after_rim_crossing() -> None:
    with pytest.raises(ValidationError, match="after rim crossing"):
        GroundTruthAnnotation(
            event_id="event_0001",
            segment_id="segment_01",
            label=EventLabel.MADE,
            shot_release_sec=20.0,
            rim_crossing_sec=19.0,
            anchor_sec=19.0,
            annotator="tester",
        )


@pytest.mark.parametrize(
    ("label", "observability", "message"),
    [
        (EventLabel.UNCERTAIN, Observability.EVALUABLE, "uncertain"),
        (EventLabel.MISSED, Observability.NOT_EVALUABLE, "non-evaluable"),
    ],
)
def test_requires_notes_for_ambiguous_or_non_evaluable_annotations(
    label: EventLabel,
    observability: Observability,
    message: str,
) -> None:
    with pytest.raises(ValidationError, match=message):
        _annotation(label=label, observability=observability)


def test_rejects_annotation_outside_its_segment(
    selection: SegmentManifest,
) -> None:
    with pytest.raises(ValidationError, match="outside segment bounds"):
        GroundTruthManifest(
            selection_mode=selection.selection_mode,
            source_video=selection.source_video,
            segments=selection.segments,
            annotations=[_annotation(anchor_sec=80.0)],
        )


def test_rejects_duplicate_event_ids(selection: SegmentManifest) -> None:
    with pytest.raises(ValidationError, match="event IDs must be unique"):
        GroundTruthManifest(
            selection_mode=selection.selection_mode,
            source_video=selection.source_video,
            segments=selection.segments,
            annotations=[_annotation(), _annotation()],
        )


def test_completion_requires_segment_review_and_reviewed_events(
    selection: SegmentManifest,
) -> None:
    ground_truth = GroundTruthManifest(
        selection_mode=selection.selection_mode,
        source_video=selection.source_video,
        segments=selection.segments,
        annotations=[_annotation()],
        segment_reviews=[
            SegmentReview(
                segment_id="segment_01",
                reviewer="tester",
                completed=True,
            )
        ],
    )
    assert ground_truth.is_complete is False

    reviewed = upsert_annotation(
        ground_truth,
        _annotation(reviewed=True),
    )
    assert reviewed.is_complete is True
    assert reviewed.pending_segment_ids == []


def test_atomic_roundtrip_edit_remove_and_review(
    selection: SegmentManifest,
    tmp_path: Path,
) -> None:
    path = tmp_path / "annotations" / "ground_truth.json"
    ground_truth = load_ground_truth(path, selection)
    ground_truth = upsert_annotation(ground_truth, _annotation())
    ground_truth = upsert_segment_review(
        ground_truth,
        SegmentReview(
            segment_id="segment_01",
            reviewer="tester",
            completed=False,
            notes="review in progress",
        ),
    )

    assert save_ground_truth_atomic(ground_truth, path) == path
    assert load_ground_truth(path, selection) == ground_truth
    assert not list(path.parent.glob("*.tmp"))
    assert remove_annotation(ground_truth, "event_0001").annotations == []


def test_import_validates_selection_identity(
    selection: SegmentManifest,
    tmp_path: Path,
) -> None:
    path = tmp_path / "ground_truth.json"
    ground_truth = load_ground_truth(path, selection)
    payload = ground_truth.model_dump_json()
    assert import_ground_truth_atomic(payload, selection, path) == ground_truth

    other_selection = selection.model_copy(
        update={
            "source_video": SourceVideo(
                id="other",
                path="other.mp4",
                duration_sec=175.0,
            )
        }
    )
    with pytest.raises(GroundTruthStorageError, match="different source"):
        import_ground_truth_atomic(payload, other_selection, path)


def _manifest(selection: SegmentManifest, **values) -> GroundTruthManifest:
    return GroundTruthManifest(
        selection_mode=selection.selection_mode,
        source_video=selection.source_video,
        segments=selection.segments,
        **values,
    )


def test_new_ground_truth_is_schema_1_1_with_unannotated_shooters(
    selection: SegmentManifest, tmp_path: Path
) -> None:
    ground_truth = load_ground_truth(tmp_path / "missing.json", selection)
    assert ground_truth.schema_version == "1.1"
    annotation = _annotation()
    assert annotation.shooter_reviewed is False
    assert (annotation.shooter_team_id, annotation.shooter_jersey_number) == (
        None,
        None,
    )


def test_shooter_fields_null_means_not_observable_only_when_reviewed(
    selection: SegmentManifest,
) -> None:
    observed = _annotation().model_copy(
        update={
            "shooter_reviewed": True,
            "shooter_team_id": "home",
            "shooter_jersey_number": "00",
        }
    )
    not_observable = _annotation(event_id="event_0002").model_copy(
        update={"shooter_reviewed": True}
    )
    manifest = _manifest(selection, annotations=[observed, not_observable])
    reloaded = GroundTruthManifest.model_validate_json(manifest.model_dump_json())
    assert reloaded.annotations[0].shooter_jersey_number == "00"
    assert reloaded.annotations[1].shooter_team_id is None

    payload = _annotation().model_dump()
    with pytest.raises(ValidationError, match="shooter_reviewed"):
        GroundTruthAnnotation(**(payload | {"shooter_team_id": "home"}))
    for bad in ({"shooter_jersey_number": "100"}, {"shooter_team_id": "bad id"}):
        with pytest.raises(ValidationError):
            GroundTruthAnnotation(**(payload | {"shooter_reviewed": True} | bad))


def test_schema_1_0_file_loads_and_saves_unchanged(
    selection: SegmentManifest, tmp_path: Path
) -> None:
    # A file exactly as written before schema 1.1 (no shooter keys).
    legacy = _manifest(selection, schema_version="1.0", annotations=[_annotation()])
    text = legacy.model_dump_json(indent=2) + "\n"
    assert "shooter" not in text
    path = tmp_path / "ground_truth.json"
    path.write_text(text, encoding="utf-8")

    loaded = load_ground_truth(path, selection)
    assert loaded.schema_version == "1.0"
    edited = upsert_annotation(loaded, _annotation(reviewed=True))
    save_ground_truth_atomic(edited, path)
    saved = path.read_text(encoding="utf-8")
    assert '"schema_version": "1.0"' in saved and "shooter" not in saved


def test_schema_1_0_refuses_shooters_until_upgraded(
    selection: SegmentManifest,
) -> None:
    legacy = _manifest(selection, schema_version="1.0", annotations=[_annotation()])
    shooter = _annotation().model_copy(update={"shooter_reviewed": True})
    with pytest.raises(ValidationError, match=r"schema 1\.1"):
        _manifest(selection, schema_version="1.0", annotations=[shooter])

    upgraded = legacy.upgraded()
    assert upgraded.schema_version == "1.1"
    updated = upsert_annotation(upgraded, shooter)
    assert updated.annotations[0].shooter_reviewed is True
    assert '"shooter_reviewed":true' in updated.model_dump_json()
    with pytest.raises(ValidationError):
        _manifest(selection, schema_version="1.2")
