from __future__ import annotations

import pytest

from basketvision.tracking.ball_config import (
    DEFAULT_BALL_TRACKING_CONFIG,
    BallTrackerConfig,
    load_ball_tracking_config,
)
from basketvision.tracking.ball_tracker import FrameInput, track_balls

DT = 0.03  # ~33 fps like the source
CONFIG = BallTrackerConfig(
    ball_class="sports ball",
    min_confidence=0.3,
    confident_confidence=0.5,
    weak_max_gap_sec=0.1,
    camera_compensation=True,
    camera_min_response=0.2,
    gate_px=40,
    gate_growth_px_per_sec=600,
    max_speed_px_per_sec=3000,
    max_gap_sec=0.5,
    max_interpolation_gap_sec=0.35,
    min_track_observations=3,
    static_max_p90_speed_px_per_sec=200,
    overlay_video_width_px=640,
)


def _box(x: float, y: float, size: float = 20) -> tuple[float, float, float, float]:
    return (x - size / 2, y - size / 2, x + size / 2, y + size / 2)


def _frames(balls_per_frame, shifts=None, responses=None) -> list[FrameInput]:
    frames = []
    for i, balls in enumerate(balls_per_frame):
        shift = None if i == 0 else (shifts[i] if shifts else (0.0, 0.0))
        response = None if i == 0 else (responses[i] if responses else 0.9)
        frames.append(
            FrameInput(
                decode_index=i,
                time_sec=round(i * DT, 4),
                camera_shift_px=shift,
                camera_response=response,
                balls=tuple((_box(x, y), c) for x, y, c in balls),
            )
        )
    return frames


def _ball_tracks(result):
    return [t for t in result["tracks"] if t["class"] == "ball"]


def test_moving_ball_is_one_observed_track() -> None:
    frames = _frames([[(100 + 10 * i, 200, 0.8)] for i in range(30)])
    result = track_balls(frames, CONFIG)

    (track,) = result["tracks"]
    assert track["class"] == "ball" and track["observations"] == 30
    assert track["median_speed_px_per_sec"] == pytest.approx(10 / DT, rel=1e-3)
    assert all(
        f["status"] == "observed" and f["track_id"] == 1 for f in result["frames"]
    )


def test_short_gap_is_interpolated_and_flagged_long_gap_is_not() -> None:
    def x(i: int) -> float:
        return 100 + 10 * i

    balls = [[(x(i), 200, 0.8)] for i in range(40)]
    for i in range(10, 15):  # 5 missing frames = 0.18 s: filled
        balls[i] = []
    for i in range(25, 38):  # 13 missing frames = 0.42 s: kept missing
        balls[i] = []
    result = track_balls(_frames(balls), CONFIG)

    statuses = [f["status"] for f in result["frames"]]
    assert statuses[10:15] == ["interpolated"] * 5
    assert statuses[25:38] == ["missing"] * 13
    assert result["frames"][12]["confidence"] is None
    filled = result["frames"][12]["box"]
    assert (filled[0] + filled[2]) / 2 == pytest.approx(x(12))
    # The long gap stays inside one track (max_gap 0.5 s) but is not filled.
    assert len(_ball_tracks(result)) == 1


def test_weak_detections_do_not_bridge_long_gaps() -> None:
    # Two weak false positives 300 px apart, separated by 0.3 s: a confident
    # ball could be linked across, weak detections must not be.
    balls = [[(100, 100, 0.35)] for _ in range(10)] + [[] for _ in range(10)]
    balls += [[(400, 100, 0.35)] for _ in range(10)]
    result = track_balls(_frames(balls), CONFIG)
    assert [t["observations"] for t in result["tracks"]] == [10, 10]

    confident = [
        [(100 + 30 * i, 100, 0.8)] if not 10 <= i < 20 else [] for i in range(30)
    ]
    result = track_balls(_frames(confident), CONFIG)
    assert [t["observations"] for t in result["tracks"]] == [20]


def test_crossing_balls_keep_their_identities() -> None:
    balls = [
        [(100 + 10 * i, 100 + 5 * i, 0.8), (400 - 10 * i, 100 + 5 * i, 0.7)]
        for i in range(31)
    ]
    result = track_balls(_frames(balls), CONFIG)

    tracks = _ball_tracks(result)
    assert len(tracks) == 2
    left_to_right = next(t for t in tracks if t["points"][0]["box"][0] < 200)
    xs = [(p["box"][0] + p["box"][2]) / 2 for p in left_to_right["points"]]
    assert xs == sorted(xs)  # never swapped onto the other ball
    assert result["frames"][20]["competing_tracks"] == 1


def test_implausible_jump_starts_a_new_track() -> None:
    balls = [[(100 + 5 * i, 200, 0.8)] for i in range(10)]
    # 0.03 s later the "ball" is 150 px away: 5000 px/s > 3000 px/s.
    balls += [[(195 + 150 + 5 * i, 200, 0.8)] for i in range(10)]
    config = CONFIG.model_copy(update={"gate_px": 200})
    result = track_balls(_frames(balls), config)

    assert [t["observations"] for t in result["tracks"]] == [10, 10]
    assert result["tracks"][0]["rejected_jumps"] >= 1


def test_static_false_positive_is_flagged_even_during_a_pan() -> None:
    # A floor mark fixed in the world while the camera pans 8 px/frame: in the
    # image it moves, but the camera shift explains all of it.
    shifts = [(8.0, 0.0)] * 40
    balls = [[(300 + 8 * i, 500, 0.5), (100 + 30 * i, 200, 0.8)] for i in range(40)]
    result = track_balls(_frames(balls, shifts=shifts), CONFIG)

    classes = sorted(t["class"] for t in result["tracks"])
    assert classes == ["ball", "static"]
    static = next(t for t in result["tracks"] if t["class"] == "static")
    assert static["p90_speed_px_per_sec"] == pytest.approx(0.0)
    assert all(f["competing_tracks"] == 0 for f in result["frames"])
    assert all(f["box"][1] < 300 for f in result["frames"])  # the real ball


def test_weak_detections_in_consecutive_frames_link_at_low_frame_rate() -> None:
    frames = [
        FrameInput(
            i, i * 0.1, None if i == 0 else (0.0, 0.0), 0.9, ((_box(50, 50), 0.35),)
        )
        for i in range(10)
    ]
    result = track_balls(frames, CONFIG)
    assert [t["observations"] for t in result["tracks"]] == [10]


def test_static_track_does_not_steal_a_ball_reappearing_after_a_gap() -> None:
    # The ball (confident) is lost for 0.21 s and reappears 60 px off its
    # predicted position; a weak static track sits closer (34 px) in absolute
    # pixels but much closer relative to its own small gate.
    balls = [[(300 + 20 * i, 300, 0.8), (545, 330, 0.35)] for i in range(10)]
    balls += [[(545, 330, 0.35)] for _ in range(6)]
    balls += [[(560 + 20 * i, 300, 0.8), (545, 330, 0.35)] for i in range(10)]
    balls[16] = [(560, 300, 0.8)]  # the static detection flickers off
    result = track_balls(_frames(balls), CONFIG)

    ball_tracks = _ball_tracks(result)
    assert [t["observations"] for t in ball_tracks] == [20]
    assert all(abs(p["box"][1] + 10 - 300) < 1 for p in ball_tracks[0]["points"])


def test_slow_but_carried_ball_is_not_static() -> None:
    # Held almost still, then dribbled: the 90th-percentile speed is high.
    xs = [500.0] * 20 + [500 + 15 * i for i in range(1, 11)]
    result = track_balls(_frames([[(x, 300, 0.7)] for x in xs]), CONFIG)
    (track,) = result["tracks"]
    assert track["class"] == "ball"
    assert track["median_speed_px_per_sec"] == pytest.approx(0.0)


def test_isolated_detections_are_noise() -> None:
    balls = [[] for _ in range(30)]
    balls[5] = [(500, 500, 0.9)]
    balls[20] = [(100, 100, 0.9)]
    result = track_balls(_frames(balls), CONFIG)

    assert {t["class"] for t in result["tracks"]} == {"noise"}
    assert all(f["status"] == "missing" for f in result["frames"])


def test_low_confidence_and_duplicates_are_ignored() -> None:
    balls = [[(100 + 10 * i, 200, 0.8), (101 + 10 * i, 201, 0.6)] for i in range(10)]
    balls[3].append((800, 800, 0.2))  # below the floor
    result = track_balls(_frames(balls), CONFIG)

    (track,) = result["tracks"]
    assert track["observations"] == 10
    assert track["confidence_mean"] == pytest.approx(0.8)


def test_unreliable_camera_shift_is_not_applied_and_flagged() -> None:
    shifts = [(8.0, 0.0)] * 5
    responses = [None, 0.9, 0.05, 0.9, 0.9]
    frames = _frames([[] for _ in range(5)], shifts=shifts, responses=responses)
    result = track_balls(frames, CONFIG)

    assert result["camera_offsets_px"] == [[0, 0], [8, 0], [8, 0], [16, 0], [24, 0]]
    assert [f["camera_reliable"] for f in result["frames"]] == [
        True,
        True,
        False,
        True,
        True,
    ]


def test_frames_must_be_time_ordered() -> None:
    frames = _frames([[], []])
    with pytest.raises(ValueError, match="increasing"):
        track_balls(list(reversed(frames)), CONFIG)


def test_repository_config_is_valid() -> None:
    config = load_ball_tracking_config(DEFAULT_BALL_TRACKING_CONFIG)
    assert config.tracking.max_interpolation_gap_sec <= config.tracking.max_gap_sec
