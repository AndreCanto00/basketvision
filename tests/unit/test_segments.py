from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from basketvision.annotation.schema import (
    Difficulty,
    Segment,
    SegmentManifest,
    SelectionMode,
    SourceVideo,
)
from basketvision.annotation.storage import (
    SegmentStorageError,
    load_manifest,
    remove_segment,
    save_manifest_atomic,
    upsert_segment,
)


@pytest.fixture
def source_video() -> SourceVideo:
    return SourceVideo(id="source123", path="data/raw/game.mp4", duration_sec=900.0)


def _segment(
    segment_id: str,
    start_sec: float,
    difficulty: Difficulty,
    *,
    duration_sec: float = 120.0,
) -> Segment:
    return Segment(
        id=segment_id,
        start_sec=start_sec,
        end_sec=start_sec + duration_sec,
        difficulty=difficulty,
        notes="test",
    )


@pytest.mark.parametrize("duration_sec", [120.0, 300.0])
def test_standard_manifest_accepts_inclusive_duration_boundaries(
    source_video: SourceVideo,
    duration_sec: float,
) -> None:
    segment = _segment("segment_01", 0.0, Difficulty.EASY, duration_sec=duration_sec)
    manifest = SegmentManifest(source_video=source_video, segments=[segment])
    assert manifest.segments[0].end_sec - manifest.segments[0].start_sec == duration_sec


@pytest.mark.parametrize("duration_sec", [119.999, 300.001])
def test_standard_manifest_rejects_duration_outside_two_to_five_minutes(
    source_video: SourceVideo,
    duration_sec: float,
) -> None:
    with pytest.raises(ValidationError, match="segment duration"):
        SegmentManifest(
            source_video=source_video,
            segments=[
                _segment(
                    "segment_01",
                    0.0,
                    Difficulty.EASY,
                    duration_sec=duration_sec,
                )
            ],
        )


@pytest.mark.parametrize("duration_sec", [60.0, 300.0])
def test_pilot_manifest_accepts_inclusive_duration_boundaries(
    source_video: SourceVideo,
    duration_sec: float,
) -> None:
    manifest = SegmentManifest(
        selection_mode=SelectionMode.SHORT_VIDEO_PILOT,
        source_video=source_video,
        segments=[
            _segment(
                "pilot",
                0.0,
                Difficulty.MEDIUM,
                duration_sec=duration_sec,
            )
        ],
    )
    assert manifest.is_complete is True
    assert manifest.required_segment_count == 1
    assert manifest.minimum_segment_duration_sec == 60.0


def test_pilot_manifest_rejects_shorter_than_one_minute(
    source_video: SourceVideo,
) -> None:
    with pytest.raises(ValidationError, match="at least 60 seconds"):
        SegmentManifest(
            selection_mode=SelectionMode.SHORT_VIDEO_PILOT,
            source_video=source_video,
            segments=[
                _segment(
                    "pilot",
                    0.0,
                    Difficulty.MEDIUM,
                    duration_sec=59.999,
                )
            ],
        )


def test_pilot_manifest_rejects_more_than_one_segment(
    source_video: SourceVideo,
) -> None:
    with pytest.raises(ValidationError, match="exactly one segment"):
        SegmentManifest(
            selection_mode=SelectionMode.SHORT_VIDEO_PILOT,
            source_video=source_video,
            segments=[
                _segment("pilot_1", 0.0, Difficulty.EASY, duration_sec=60.0),
                _segment("pilot_2", 60.0, Difficulty.HARD, duration_sec=60.0),
            ],
        )


def test_complete_manifest_requires_one_segment_per_difficulty(
    source_video: SourceVideo,
) -> None:
    manifest = SegmentManifest(
        source_video=source_video,
        segments=[
            _segment("easy", 0.0, Difficulty.EASY),
            _segment("medium", 180.0, Difficulty.MEDIUM),
            _segment("hard", 360.0, Difficulty.HARD),
        ],
    )
    assert manifest.is_complete is True
    assert manifest.missing_difficulties == []


def test_rejects_overlap(source_video: SourceVideo) -> None:
    with pytest.raises(ValidationError, match="overlap"):
        SegmentManifest(
            source_video=source_video,
            segments=[
                _segment("easy", 0.0, Difficulty.EASY),
                _segment("medium", 100.0, Difficulty.MEDIUM),
            ],
        )


def test_allows_adjacent_segments(source_video: SourceVideo) -> None:
    manifest = SegmentManifest(
        source_video=source_video,
        segments=[
            _segment("easy", 0.0, Difficulty.EASY),
            _segment("medium", 120.0, Difficulty.MEDIUM),
        ],
    )
    assert len(manifest.segments) == 2


def test_rejects_duplicate_difficulty(source_video: SourceVideo) -> None:
    with pytest.raises(ValidationError, match="difficulty"):
        SegmentManifest(
            source_video=source_video,
            segments=[
                _segment("easy_1", 0.0, Difficulty.EASY),
                _segment("easy_2", 180.0, Difficulty.EASY),
            ],
        )


def test_rejects_segment_outside_source(source_video: SourceVideo) -> None:
    with pytest.raises(ValidationError, match="source duration"):
        SegmentManifest(
            source_video=source_video,
            segments=[_segment("hard", 800.0, Difficulty.HARD)],
        )


def test_atomic_storage_roundtrip_and_edit(
    source_video: SourceVideo,
    tmp_path: Path,
) -> None:
    path = tmp_path / "nested" / "segments.json"
    manifest = SegmentManifest(source_video=source_video)
    manifest = upsert_segment(
        manifest,
        _segment("easy", 0.0, Difficulty.EASY),
    )

    assert save_manifest_atomic(manifest, path) == path
    loaded = load_manifest(path, source_video)
    assert loaded == manifest
    assert not list(path.parent.glob("*.tmp"))

    updated_segment = _segment("easy", 10.0, Difficulty.EASY)
    updated = upsert_segment(loaded, updated_segment)
    assert updated.segments == [updated_segment]
    assert remove_segment(updated, "easy").segments == []


def test_new_manifest_uses_requested_pilot_mode(
    source_video: SourceVideo,
    tmp_path: Path,
) -> None:
    manifest = load_manifest(
        tmp_path / "missing.json",
        source_video,
        default_selection_mode=SelectionMode.SHORT_VIDEO_PILOT,
    )
    assert manifest.selection_mode is SelectionMode.SHORT_VIDEO_PILOT


def test_load_rejects_different_source(
    source_video: SourceVideo,
    tmp_path: Path,
) -> None:
    path = tmp_path / "segments.json"
    save_manifest_atomic(SegmentManifest(source_video=source_video), path)
    other = SourceVideo(id="other", path="other.mp4", duration_sec=900.0)

    with pytest.raises(SegmentStorageError, match="different source"):
        load_manifest(path, other)


def test_load_rejects_malformed_json(
    source_video: SourceVideo,
    tmp_path: Path,
) -> None:
    path = tmp_path / "segments.json"
    path.write_text("not-json", encoding="utf-8")

    with pytest.raises(SegmentStorageError, match="valid segment manifest"):
        load_manifest(path, source_video)
