from __future__ import annotations

from pathlib import Path

import pytest

from basketvision.players.shooter import (
    Candidate,
    ascent_start,
    ball_distance,
    decide,
    load_shooter_config,
    track_identity,
)

CONFIG = load_shooter_config(
    Path(__file__).parents[2] / "configs" / "shooter_attribution.yaml"
)


def _ball(y: int, x: int = 50) -> list[int]:
    return [x - 5, y - 5, x + 5, y + 5]


def _player(track_id: int, x: int, team: str, cls: str = "player") -> Candidate:
    return Candidate(track_id, [x - 20, 100, x + 20, 300], team, None, "no_number", cls)


def test_ball_distance_to_the_upper_body() -> None:
    box = [0, 100, 40, 300]  # height 200, upper 60%: y 100-220
    assert ball_distance(_ball(150, 20), box, 0.6) == 0.0
    assert ball_distance(_ball(260, 20), box, 0.6) == pytest.approx(0.2)
    assert ball_distance(_ball(80, 20), box, 0.6) == pytest.approx(0.1)


def test_ascent_start_walks_back_from_the_apex() -> None:
    ys = [200, 210, 205, 180, 150, 120, 125]
    frames = [(i, i / 30, _ball(y)) for i, y in enumerate(ys)]
    assert ascent_start(frames, 3) == (1, 5)


def _frames(ys: list[int]) -> list[tuple[int, float, list[int]]]:
    return [(i, i / 30, _ball(y)) for i, y in enumerate(ys)]


def test_decide_most_holding_frames_tie_break_and_ambiguous() -> None:
    frames = _frames([200, 190, 180, 170, 160, 150, 60])
    shooter, other = _player(1, 50, "team_a"), _player(2, 55, "team_b")
    # The shooter holds the ball in 6 frames, the other in 2: clear winner.
    candidates = {i: [shooter] for i in range(6)} | {
        4: [shooter, other],
        5: [shooter, other],
    }
    decision = decide(frames, candidates, {}, 0.2, CONFIG)
    assert decision.reason == "most_holding_frames"
    assert decision.shooter is not None and decision.shooter.track_id == 1
    assert decision.shooter.frames == 6
    # Both hold it equally: a shot class on one of them decides...
    both = {i: [shooter, other] for i in range(6)}
    jump = {2: [(0.1, "player-jump-shot")]}
    decision = decide(frames, both, jump, 0.2, CONFIG)
    assert decision.reason == "shot_class_tie_break"
    assert decision.shooter is not None and decision.shooter.track_id == 2
    # ...none or both: null.
    assert decide(frames, both, {}, 0.2, CONFIG).reason == "ambiguous"
    both_classes = jump | {1: [(0.1, "player-layup-dunk")]}
    assert decide(frames, both, both_classes, 0.2, CONFIG).shooter is None
    # A block class does not count as support.
    block = {2: [(0.1, "player-shot-block")]}
    assert decide(frames, both, block, 0.2, CONFIG).reason == "ambiguous"
    assert decide([], {}, {}, 0.2, CONFIG).reason == "no_ball_observed"
    assert decide(frames, {}, {}, 0.2, CONFIG).reason == "no_player_holds_the_ball"


def test_track_identity_respects_switches_and_takes() -> None:
    span = {"team_id": "team_a", "number": "6", "start_sec": 10.0, "end_sec": 12.0}
    open_ = {"spans": [span | {"end_reason": "open", "closed_sec": None}]}
    assert track_identity(open_, 11.0, 3.0) == ("team_a", "6", 0.0)
    assert track_identity(open_, 14.0, 3.0) == ("team_a", "6", 2.0)
    assert track_identity(open_, 16.0, 3.0) == (None, None, None)  # too far
    assert track_identity(open_, 8.0, 3.0) == ("team_a", "6", 2.0)  # before
    taken = {"spans": [span | {"end_reason": "taken", "closed_sec": 13.0}]}
    assert track_identity(taken, 12.5, 3.0) == ("team_a", "6", 0.5)
    assert track_identity(taken, 13.5, 3.0) == (None, None, None)
    switched = {
        "spans": [
            span | {"end_reason": "switch", "closed_sec": 14.0},
            {"team_id": "team_b", "number": "4", "start_sec": 14.0,
             "end_sec": 15.0, "end_reason": "open", "closed_sec": None},
        ]
    }  # fmt: skip
    assert track_identity(switched, 13.0, 3.0) == (None, None, None)
