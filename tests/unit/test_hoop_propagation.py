from __future__ import annotations

import numpy as np
import pytest

from basketvision.annotation.hoop import HoopRoiEntry, HoopRoiManifest
from basketvision.annotation.schema import SourceVideo
from basketvision.models.base import Roi
from basketvision.tracking.hoop_propagation import (
    DEFAULT_HOOP_TRACKING_CONFIG,
    FrameRef,
    HoopTrackingConfig,
    TrackStatus,
    UnknownReason,
    load_hoop_tracking_config,
    prepare_frame,
    track_hoop,
)

WIDTH, HEIGHT = 320, 200
SOURCE = SourceVideo(id="synthetic", path="unused.mp4", duration_sec=100.0)
CONFIG = HoopTrackingConfig(
    schema_version="1.0",
    content_roi=Roi(x1=0, y1=0, x2=WIDTH, y2=HEIGHT),
    downscale=1,
    context_margin_px=10,
    search_radius_px=30,
    max_step_px=30,
    min_score=0.6,
    min_anchor_score=0.5,
    template_update_min_score=0.9,
    template_update_rate=0.1,
    max_failed_frames=3,
    reacquire=True,
    reacquire_min_score=0.85,
    conflict_px=8,
    overlay_video_width_px=320,
)
# The hoop sits at world x 300..330, y 60..90 of a textured "court".
HOOP_WORLD = (300, 60, 330, 90)


def _world(seed: int = 7, width: int = 900) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(HEIGHT, width), dtype=np.uint8)


def _view(world: np.ndarray, camera_x: int) -> np.ndarray:
    gray = world[:, camera_x : camera_x + WIDTH]
    return np.repeat(gray[:, :, None], 3, axis=2)


def _visible(entry_id: str, time: float, camera_x: int, **overrides) -> HoopRoiEntry:
    x1, y1, x2, y2 = HOOP_WORLD
    values = {
        "id": entry_id,
        "keyframe_sec": time,
        "valid_from_sec": time,
        "valid_to_sec": time + 0.1,
        "status": "visible",
        "side": "right",
        "box": Roi(x1=x1 - camera_x, y1=y1, x2=x2 - camera_x, y2=y2),
        "annotator": "tester",
    }
    values.update(overrides)
    return HoopRoiEntry(**values)


def _run(rgb_frames, entries, **kwargs):
    refs = [FrameRef(i, round(i * 0.1, 3)) for i in range(len(rgb_frames))]
    manifest = HoopRoiManifest(
        source_video=SOURCE,
        frame_width_px=WIDTH,
        frame_height_px=HEIGHT,
        entries=entries,
    )
    frames = [prepare_frame(f, CONFIG) for f in rgb_frames]
    return track_hoop(refs, frames, manifest, CONFIG, **kwargs)


def test_box_follows_a_camera_pan_frame_by_frame() -> None:
    world = _world()
    cameras = [100 + 6 * i for i in range(20)]
    records = _run([_view(world, c) for c in cameras], [_visible("k", 0.0, 100)])

    assert records[0].status is TrackStatus.ANNOTATED
    for record, camera in zip(records[1:], cameras[1:], strict=True):
        assert record.status is TrackStatus.PROPAGATED
        assert record.anchor_id == "k" and record.side.value == "right"
        assert record.box.x1 == HOOP_WORLD[0] - camera
        assert record.box.y1 == HOOP_WORLD[1]
        assert record.score > 0.95
    # The manual box is constant over 0.0-0.1 s; frame 1 is already outside it.
    assert records[0].offset_from_manual_px == 0.0
    assert records[1].manual_entry_id is None


def test_occlusion_gives_unknown_then_lost_then_reacquires() -> None:
    world, crowd = _world(), _world(seed=99)
    rgb = [_view(world, 100) for _ in range(5)]
    rgb += [_view(crowd, 0) for _ in range(6)]  # cut away: no hoop anywhere
    rgb += [_view(world, 140) for _ in range(4)]  # back, camera moved 40 px
    records = _run(rgb, [_visible("k", 0.0, 100)])

    assert all(r.status is TrackStatus.PROPAGATED for r in records[1:5])
    hidden = records[5:11]
    assert all(r.status is TrackStatus.UNKNOWN and r.box is None for r in hidden)
    assert {r.reason for r in hidden[:3]} <= {
        UnknownReason.LOW_SCORE,
        UnknownReason.DRIFT,
        UnknownReason.IMPLAUSIBLE_JUMP,
    }
    assert all(r.reason is UnknownReason.LOST for r in hidden[3:])
    back = records[11]
    assert back.status is TrackStatus.PROPAGATED and back.reacquired
    assert back.box.x1 == HOOP_WORLD[0] - 140
    assert all(r.status is TrackStatus.PROPAGATED for r in records[12:])


def test_reacquire_can_be_disabled() -> None:
    world, crowd = _world(), _world(seed=99)
    rgb = [_view(world, 100)] + [_view(crowd, 0)] * 4 + [_view(world, 100)] * 2
    refs = [FrameRef(i, i * 0.1) for i in range(len(rgb))]
    manifest = HoopRoiManifest(
        source_video=SOURCE,
        frame_width_px=WIDTH,
        frame_height_px=HEIGHT,
        entries=[_visible("k", 0.0, 100)],
    )
    config = CONFIG.model_copy(update={"reacquire": False})
    frames = [prepare_frame(f, config) for f in rgb]

    records = track_hoop(refs, frames, manifest, config)

    assert [r.reason for r in records[4:]] == [UnknownReason.LOST] * 3


def test_not_visible_interval_blocks_propagation() -> None:
    world = _world()
    rgb = [_view(world, 100) for _ in range(10)]
    hidden = HoopRoiEntry(
        id="h",
        keyframe_sec=0.35,
        valid_from_sec=0.3,
        valid_to_sec=0.5,
        status="not_visible",
        annotator="tester",
    )
    records = _run(rgb, [_visible("k", 0.0, 100), hidden])

    assert [r.status for r in records[:3]] == [
        TrackStatus.ANNOTATED,
        TrackStatus.PROPAGATED,
        TrackStatus.PROPAGATED,
    ]
    assert all(r.status is TrackStatus.NOT_VISIBLE for r in records[3:5])
    assert records[3].anchor_id == "h" and records[3].box is None
    # The hoop is in the picture again, but no keyframe pass crosses the gap.
    assert all(r.reason is UnknownReason.NO_ANCHOR for r in records[5:])


def test_disagreeing_keyframes_give_conflict_instead_of_a_guess() -> None:
    world = _world()
    rgb = [_view(world, 100) for _ in range(8)]
    wrong = _visible("b", 0.7, 100)
    wrong = wrong.model_copy(
        update={"box": Roi(x1=240, y1=60, x2=270, y2=90)}  # 40 px off the hoop
    )
    records = _run(rgb, [_visible("a", 0.0, 100), wrong])

    assert records[0].status is TrackStatus.ANNOTATED
    assert records[7].status is TrackStatus.ANNOTATED
    middle = records[1:7]
    assert all(r.status is TrackStatus.UNKNOWN for r in middle)
    assert all(r.reason is UnknownReason.CONFLICT for r in middle)


def test_hoop_leaving_the_picture_never_gets_a_box_outside() -> None:
    world = _world()
    # The hoop (world x 300) drifts left and out of the 320 px view.
    cameras = [100 + 30 * i for i in range(12)]
    records = _run([_view(world, c) for c in cameras], [_visible("k", 0.0, 100)])

    for record in records:
        if record.box is not None:
            assert 0 <= record.box.x1 and record.box.x2 <= WIDTH
    assert records[-1].status is TrackStatus.UNKNOWN
    assert records[-1].reason in {UnknownReason.OUT_OF_VIEW, UnknownReason.LOST}


def test_excluding_the_only_anchor_leaves_everything_unknown() -> None:
    world = _world()
    rgb = [_view(world, 100) for _ in range(4)]
    records = _run(rgb, [_visible("k", 0.0, 100)], exclude_ids=frozenset({"k"}))

    assert all(r.reason is UnknownReason.NO_ANCHOR for r in records)


def test_repository_config_is_valid() -> None:
    config = load_hoop_tracking_config(DEFAULT_HOOP_TRACKING_CONFIG)
    assert config.min_anchor_score <= config.min_score <= config.reacquire_min_score


def test_frames_and_refs_must_align() -> None:
    with pytest.raises(ValueError, match="same length"):
        track_hoop([FrameRef(0, 0.0)], [], None, CONFIG)  # type: ignore[arg-type]
