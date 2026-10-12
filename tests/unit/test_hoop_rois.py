from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from basketvision.annotation.hoop import (
    HoopRoiEntry,
    HoopRoiManifest,
    HoopRoiStorageError,
    import_hoop_rois_atomic,
    load_hoop_rois,
    next_entry_id,
    remove_entry,
    save_hoop_rois_atomic,
    upsert_entry,
)
from basketvision.annotation.schema import SourceVideo
from basketvision.models.base import Roi

SOURCE = SourceVideo(id="abc123", path="data/raw/game.mp4", duration_sec=100.0)


def _visible(entry_id: str, start: float, end: float, **overrides) -> HoopRoiEntry:
    values = {
        "id": entry_id,
        "keyframe_sec": start,
        "valid_from_sec": start,
        "valid_to_sec": end,
        "status": "visible",
        "side": "right",
        "box": Roi(x1=100, y1=50, x2=160, y2=100),
        "annotator": "tester",
    }
    values.update(overrides)
    return HoopRoiEntry(**values)


def _manifest(*entries: HoopRoiEntry) -> HoopRoiManifest:
    return HoopRoiManifest(
        source_video=SOURCE,
        frame_width_px=640,
        frame_height_px=360,
        entries=list(entries),
    )


def test_visible_entry_requires_box_and_side() -> None:
    with pytest.raises(ValidationError, match="box and a side"):
        _visible("h1", 0, 5, side=None)
    with pytest.raises(ValidationError, match="box and a side"):
        _visible("h1", 0, 5, box=None)


def test_not_visible_entry_forbids_a_box() -> None:
    entry = HoopRoiEntry(
        id="h1",
        keyframe_sec=1,
        valid_from_sec=0,
        valid_to_sec=5,
        status="not_visible",
        annotator="tester",
    )
    assert entry.box is None
    with pytest.raises(ValidationError, match="cannot have a box"):
        _visible("h2", 0, 5, status="not_visible")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"keyframe_sec": 9.0}, "inside the validity interval"),
        ({"valid_to_sec": 0.0, "keyframe_sec": 0.0}, "positive length"),
        ({"box": Roi(x1=10, y1=10, x2=14, y2=40)}, "at least 8 px"),
    ],
)
def test_entry_bounds_are_validated(overrides: dict, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _visible("h1", 0, 5, **overrides)


def test_manifest_rejects_overlaps_out_of_frame_and_past_end() -> None:
    with pytest.raises(ValidationError, match="overlap"):
        _manifest(_visible("a", 0, 5), _visible("b", 4, 8))
    with pytest.raises(ValidationError, match="exceeds the frame"):
        _manifest(_visible("a", 0, 5, box=Roi(x1=600, y1=10, x2=700, y2=60)))
    with pytest.raises(ValidationError, match="ends after the source"):
        _manifest(_visible("a", 90, 101))
    with pytest.raises(ValidationError, match="unique"):
        _manifest(_visible("a", 0, 5), _visible("a", 6, 8))


def test_adjacent_intervals_are_allowed_and_lookup_is_half_open() -> None:
    manifest = _manifest(_visible("a", 0, 5), _visible("b", 5, 8))

    assert manifest.entry_at(4.999).id == "a"
    assert manifest.entry_at(5.0).id == "b"
    assert manifest.entry_at(8.0) is None
    assert manifest.entry_at(50.0) is None


def test_coverage_splits_visible_not_visible_and_unknown() -> None:
    hidden = HoopRoiEntry(
        id="h",
        keyframe_sec=6,
        valid_from_sec=6,
        valid_to_sec=8,
        status="not_visible",
        annotator="tester",
    )
    manifest = _manifest(_visible("a", 0, 5), hidden)

    coverage = manifest.coverage(2.0, 12.0)

    assert coverage == {
        "visible": pytest.approx(3.0),
        "not_visible": pytest.approx(2.0),
        "unknown": pytest.approx(5.0),
    }


def test_upsert_remove_and_ids() -> None:
    manifest = _manifest()
    assert next_entry_id(manifest) == "hoop_0001"
    manifest = upsert_entry(manifest, _visible("hoop_0001", 10, 20))
    manifest = upsert_entry(manifest, _visible("hoop_0002", 0, 5))
    assert [e.id for e in manifest.entries] == ["hoop_0002", "hoop_0001"]
    assert next_entry_id(manifest) == "hoop_0003"

    moved = upsert_entry(manifest, _visible("hoop_0001", 30, 40))
    assert moved.entry_at(15) is None and moved.entry_at(35).id == "hoop_0001"
    assert [e.id for e in remove_entry(moved, "hoop_0002").entries] == ["hoop_0001"]


def test_roundtrip_identity_checks_and_import(tmp_path: Path) -> None:
    path = tmp_path / "hoop_rois.json"
    empty = load_hoop_rois(path, SOURCE, frame_width_px=640, frame_height_px=360)
    assert empty.entries == [] and not path.exists()

    saved = upsert_entry(empty, _visible("hoop_0001", 0, 5))
    save_hoop_rois_atomic(saved, path)
    loaded = load_hoop_rois(path, SOURCE, frame_width_px=640, frame_height_px=360)
    assert loaded == saved

    with pytest.raises(HoopRoiStorageError, match="frame size"):
        load_hoop_rois(path, SOURCE, frame_width_px=320, frame_height_px=180)
    other = SOURCE.model_copy(update={"id": "zzz"})
    with pytest.raises(HoopRoiStorageError, match="different source"):
        load_hoop_rois(path, other, frame_width_px=640, frame_height_px=360)

    target = tmp_path / "imported.json"
    imported = import_hoop_rois_atomic(
        path.read_text(), SOURCE, target, frame_width_px=640, frame_height_px=360
    )
    assert imported == saved and target.is_file()
    with pytest.raises(HoopRoiStorageError, match="invalid"):
        import_hoop_rois_atomic(
            "{}", SOURCE, target, frame_width_px=640, frame_height_px=360
        )
