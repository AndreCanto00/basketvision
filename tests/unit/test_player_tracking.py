from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from basketvision.config import ConfigError
from basketvision.players.tracking import (
    Track,
    WindowFrame,
    cumulative_offsets,
    load_player_tracking_config,
    max_jump,
    summarize_window,
    suppress_duplicates,
    track_record,
    track_window,
)

REPO_CONFIG = Path(__file__).parents[2] / "configs" / "player_tracking.yaml"
CONFIG = load_player_tracking_config(REPO_CONFIG)


def _det(box: list[int], name: str = "player", confidence: float = 0.9) -> dict:
    return {
        "class_id": 0,
        "class_name": name,
        "detection_confidence": confidence,
        "bbox_xyxy": box,
    }


def test_repository_config_loads_and_rejects_unknown_keys(tmp_path: Path) -> None:
    assert CONFIG.bytetrack.track_activation_threshold == 0.5
    path = tmp_path / "bad.yaml"
    path.write_text(REPO_CONFIG.read_text().replace("nms_iou:", "nms_iou_x:"))
    with pytest.raises(ConfigError):
        load_player_tracking_config(path)


def test_suppress_duplicates_keeps_best_box_and_its_absorbed_classes() -> None:
    kept = suppress_duplicates(
        [
            _det([0, 0, 50, 150], "referee", 0.6),
            _det([2, 1, 51, 152], "player", 0.7),
            _det([200, 0, 250, 150], "player", 0.5),
        ],
        0.7,
    )
    assert [(k["class_name"], k["suppressed_classes"]) for k in kept] == [
        ("player", ["referee"]),
        ("player", []),
    ]


def test_cumulative_offsets_skip_unreliable_shifts() -> None:
    offsets, reliable = cumulative_offsets(
        [(None, None), ((10.0, 0.0), 0.5), ((5.0, 1.0), 0.1), ((-2.0, 2.0), 0.9)],
        CONFIG.camera,
    )
    assert offsets == [(0, 0), (10, 0), (10, 0), (8, 2)]
    assert reliable == [True, True, False, True]
    off = CONFIG.camera.model_copy(update={"compensation": False})
    assert cumulative_offsets([(None, None), ((10.0, 0.0), 0.5)], off)[0][1] == (0, 0)


def _panning_window(pan_px: float) -> list[WindowFrame]:
    """Two players 120 px apart standing still while the camera pans."""
    frames = []
    for i in range(40):
        shift = i * pan_px
        frames.append(
            WindowFrame(
                decode_index=i,
                source_time_sec=i / 30,
                detections=[
                    _det([int(300 + shift), 100, int(360 + shift), 280]),
                    _det([int(420 + shift), 100, int(480 + shift), 280]),
                ],
                camera_offset_px=(shift, 0.0),
            )
        )
    return frames


BYTETRACK = CONFIG.model_copy(update={"method": "bytetrack"})


@pytest.mark.parametrize(
    ("config", "first_frame"),
    [(CONFIG, 0), (BYTETRACK, 2)],
    ids=["appearance", "bytetrack"],
)
def test_track_window_keeps_identities_through_a_fast_pan(config, first_frame) -> None:
    # 70 px per frame: more than a box width, so without compensation the
    # boxes would not overlap between frames.
    frames = _panning_window(70)
    tracks = track_window(frames, "e", config)
    assert len(tracks) == 2
    # ByteTrack reports a track from its 3rd frame; the appearance tracker
    # keeps the tentative points.
    assert all(len(t.points) == 40 - first_frame for t in tracks)
    lefts = sorted(min(p["box"][0] for p in t.points) for t in tracks)
    assert lefts == [300 + first_frame * 70, 420 + first_frame * 70]
    if config.method == "bytetrack":
        # Without compensation ByteTrack never confirms a track here. (The
        # appearance tracker would follow this uniform pan by its velocity.)
        for f in frames:
            f.camera_offset_px = (0.0, 0.0)
        assert len(track_window(frames, "e", config)) == 0


def _crossing_window(appearance: bool) -> list[WindowFrame]:
    """Two players of different jerseys walk through each other."""
    white = np.zeros(128, dtype=np.float32)
    white[0] = 1.0
    blue = np.zeros(128, dtype=np.float32)
    blue[100] = 1.0
    frames = []
    for i in range(40):
        a = 200 + 8 * i  # moves right
        b = 520 - 8 * i  # moves left; full overlap around frame 20
        frames.append(
            WindowFrame(
                decode_index=i,
                source_time_sec=i / 30,
                detections=[
                    _det([a, 100, a + 60, 280])
                    | ({"appearance": white} if appearance else {}),
                    _det([b, 100, b + 60, 280])
                    | ({"appearance": blue} if appearance else {}),
                ],
            )
        )
    return frames


def test_appearance_keeps_identities_when_jerseys_cross() -> None:
    tracks = track_window(_crossing_window(True), "e", CONFIG)
    assert len(tracks) == 2
    for track in tracks:
        xs = [p["box"][0] for p in track.points]
        # Each track keeps moving in one direction: no swap at the crossing.
        steps = {np.sign(b - a) for a, b in pairwise(xs) if b != a}
        assert len(steps) == 1


def test_appearance_gate_refuses_a_different_jersey() -> None:
    white = np.zeros(128, dtype=np.float32)
    white[0] = 1.0
    blue = np.zeros(128, dtype=np.float32)
    blue[100] = 1.0
    frames = [
        WindowFrame(i, i / 30, [_det([100, 100, 160, 280]) | {"appearance": white}])
        for i in range(5)
    ] + [
        WindowFrame(i, i / 30, [_det([100, 100, 160, 280]) | {"appearance": blue}])
        for i in range(5, 10)
    ]
    # Same place, different jersey: a new track, not a continuation.
    tracks = track_window(frames, "e", CONFIG)
    assert [len(t.points) for t in tracks] == [5, 5]


def test_track_records_and_window_summary() -> None:
    frames = _panning_window(10)
    tracks = track_window(frames, "e", CONFIG)
    positions = {f.decode_index: i for i, f in enumerate(frames)}
    offsets = {f.decode_index: f.camera_offset_px for f in frames}
    records = []
    for i, raw in enumerate(tracks, start=1):
        raw.track_id = i
        records.append(track_record(raw, positions, offsets))
    first = records[0]
    assert first["majority_class"] == "player" and first["missing_frames"] == 0
    assert first["max_jump_box_heights"] == pytest.approx(0.0)
    summary = summarize_window(
        {"event_id": "e"}, frames, records, [True] * len(frames), CONFIG
    )
    assert summary["tracks"] == 2 and summary["duplicate_frames"] == 0
    assert summary["possible_id_switches"] == []
    assert summary["confident_boxes"] == 80
    assert summary["confident_boxes_in_tracks"] == sum(
        r["observations"] for r in records
    )


def test_max_jump_flags_an_identity_switch() -> None:
    points = [
        {"decode_index": 0, "source_time_sec": 0.0, "box": [0, 0, 50, 100]},
        {"decode_index": 1, "source_time_sec": 0.1, "box": [5, 0, 55, 100]},
        {"decode_index": 2, "source_time_sec": 0.2, "box": [205, 0, 255, 100]},
    ]
    jump, when = max_jump(points, {0: (0, 0), 1: (0, 0), 2: (0, 0)})
    assert jump == pytest.approx(2.0) and when == 0.2
    # The same move explained by the camera is no jump.
    assert max_jump(points, {0: (0, 0), 1: (0, 0), 2: (200, 0)})[0] < 0.1


def test_referee_majority_counts_absorbed_votes() -> None:
    track = Track(1, "e")
    for i in range(4):
        track.points.append(
            {
                "decode_index": i,
                "source_time_sec": i / 30,
                "box": [0, 0, 10, 30],
                "class_name": "player",
                "detection_confidence": 0.8,
                "suppressed_classes": ["referee", "referee"] if i < 3 else [],
            }
        )
    record = track_record(
        track, {i: i for i in range(4)}, {i: (0, 0) for i in range(4)}
    )
    assert record["class_votes"] == {"player": 4, "referee": 6}
    assert record["majority_class"] == "referee"
