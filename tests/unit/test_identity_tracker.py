from __future__ import annotations

from pathlib import Path

import numpy as np

from basketvision.players.identity_tracker import (
    ChecksConfig,
    IdentityState,
    IdentityTracker,
    NumberRead,
    candidate_numbers,
    clear_identity,
    load_identity_tracking_config,
    point_identities,
)
from basketvision.players.tracking import load_player_tracking_config

REPO = Path(__file__).parents[2]
CONFIG = load_identity_tracking_config(REPO / "configs" / "identity_tracking.yaml")
TRACKING = load_player_tracking_config(REPO / "configs" / "player_tracking.yaml")
A6, A2, B4 = ("team_a", "6"), ("team_a", "2"), ("team_b", "4")
CHECKS = ChecksConfig(every_frames=5, confirm_readings=2, switch_readings=2)


def _read(text: str, ocr: float = 0.9, det: float = 0.8, height: int = 30,
          jersey: str = "light") -> NumberRead:  # fmt: skip
    return NumberRead(text, ocr, det, height, jersey)


def test_clear_identity_needs_a_well_visible_number_of_the_list() -> None:
    teams = {"light": "team_a", "dark": "team_b"}
    allowed = {"team_a": {"6", "11"}, "team_b": {"4", "34"}}
    clear = CONFIG.clear_reading
    assert clear_identity(_read("6"), clear, teams, allowed) == A6
    assert clear_identity(_read("1"), clear, teams, allowed) == ("team_a", "11")
    assert clear_identity(_read("34", jersey="dark"), clear, teams, allowed) == (
        "team_b", "34",
    )  # fmt: skip
    # Not well visible: low OCR, weak box, small number; or not in the list.
    for read in (_read("6", ocr=0.6), _read("6", det=0.6), _read("6", height=20),
                 _read("7"), _read("6", jersey="dark"), None):  # fmt: skip
        assert clear_identity(read, clear, teams, allowed) is None


def test_state_confirms_switches_and_ignores_a_single_misread() -> None:
    state = IdentityState(CHECKS)
    assert state.due(0)
    assert not state.observe(0, A6) and state.current is None
    assert not state.due(3) and state.due(5)
    assert state.observe(5, A6) and state.current == A6
    # One different reading is not a switch...
    assert not state.observe(10, A2) and state.current == A6
    assert not state.observe(15, A6)
    # ...two agreeing ones are.
    assert not state.observe(20, A2)
    assert state.observe(25, A2) and state.current == A2
    assert [(s.start, s.end, s.identity, s.end_reason) for s in state.spans] == [
        (0, 15, A6, "switch"),
        (20, 25, A2, "open"),
    ]
    state.take_away(30)
    assert state.current is None and state.spans[-1].closed == 30


def test_point_identities_carry_but_not_across_a_switch_or_contradiction() -> None:
    state = IdentityState(CHECKS)
    for frame, identity in ((10, A6), (15, A6), (30, B4), (35, B4), (50, A2)):
        state.observe(frame, identity)
    frames = [0, 12, 20, 32, 40, 49, 55]
    assert point_identities(frames, state) == [
        (A6, "carried"),  # before the first check
        (A6, "confirmed"),
        (None, "switch_gap"),
        (B4, "confirmed"),
        (B4, "carried"),  # after the last agreeing check...
        (B4, "carried"),
        (None, "no_number"),  # ...up to a contradicting one
    ]
    # Nothing is carried back over an earlier different reading.
    other = IdentityState(CHECKS)
    for frame, identity in ((5, B4), (10, A6), (15, A6)):
        other.observe(frame, identity)
    assert point_identities([0, 7], other) == [(None, "no_number"), (A6, "carried")]


def _step(tracker: IdentityTracker, boxes, identities) -> None:
    tracker.update_with_identities(
        [np.array(b, dtype=float) for b in boxes],
        [0.9] * len(boxes),
        [None] * len(boxes),
        identities,
        [None] * len(boxes),
    )


def test_tracker_refuses_another_number_and_relinks_by_number() -> None:
    config = CONFIG.model_copy(
        update={"checks": ChecksConfig(every_frames=1, confirm_readings=2,
                                       switch_readings=2)}
    )  # fmt: skip
    tracker = IdentityTracker(TRACKING.appearance, config)
    for _ in range(5):
        _step(tracker, [(0, 0, 10, 20)], [A6])
    (track,) = tracker.tracks
    assert track.state.current == A6
    # In place of the player, a box clearly reading another number; the
    # player's number is read 1.5 box heights away (outside the motion gate).
    _step(tracker, [(0, 0, 10, 20), (30, 0, 40, 20)], [B4, A6])
    assert track.detections[-1] == (5, 1)
    # A box without a clear number in place of the player still matches.
    _step(tracker, [(30, 0, 40, 20)], [None])
    assert track.detections[-1] == (6, 0)


def test_tracker_takes_an_identity_away_from_an_older_holder() -> None:
    config = CONFIG.model_copy(
        update={"checks": ChecksConfig(every_frames=1, confirm_readings=2,
                                       switch_readings=2)}
    )  # fmt: skip
    tracker = IdentityTracker(TRACKING.appearance, config)
    for _ in range(5):  # confirmed after 3 frames, then 2 checks
        _step(tracker, [(0, 0, 10, 20), (200, 0, 210, 20)], [A6, None])
    first, second = tracker.tracks
    assert first.state.current == A6 and second.state.current is None
    for _ in range(2):
        _step(tracker, [(0, 0, 10, 20), (200, 0, 210, 20)], [None, A6])
    assert second.state.current == A6
    assert first.state.current is None
    assert first.state.spans[-1].end_reason == "taken"


def test_candidate_numbers_need_clear_readings_outside_the_list() -> None:
    teams = {"light": "team_a", "dark": "team_b"}
    listed = {"team_a": {"6", "11"}, "team_b": {"4"}}
    reads = [_read("5")] * 6 + [_read("1")] * 9 + [_read("21", jersey="dark")] * 5
    reads += [_read("21", jersey="dark", ocr=0.5)] * 3  # not clear
    assert candidate_numbers(reads, CONFIG, teams, listed) == {"team_a": {"5"}}


def test_point_identities_limit_the_carry() -> None:
    state = IdentityState(CHECKS)
    for frame in (20, 25):
        state.observe(frame, A6)
    labels = point_identities([5, 15, 30, 40], state, max_carry=5)
    assert labels == [
        (None, "no_number"),
        (A6, "carried"),
        (A6, "carried"),
        (None, "no_number"),
    ]


def test_a_tentative_track_does_not_take_an_identity() -> None:
    config = CONFIG.model_copy(
        update={"checks": ChecksConfig(every_frames=1, confirm_readings=1,
                                       switch_readings=1)}
    )  # fmt: skip
    tracker = IdentityTracker(TRACKING.appearance, config)
    for _ in range(4):
        _step(tracker, [(0, 0, 10, 20)], [A6])
    (first,) = tracker.tracks
    assert first.state.current == A6
    # A box far away reads A6 for two frames, then disappears: its track is
    # never confirmed (3 frames needed) and must not take A6.
    for _ in range(2):
        _step(tracker, [(0, 0, 10, 20), (300, 0, 310, 20)], [None, A6])
    _step(tracker, [(0, 0, 10, 20)], [None])
    assert first.state.current == A6


def test_a_taken_identity_is_carried_until_it_is_taken() -> None:
    state = IdentityState(CHECKS)
    for frame in (10, 15):
        state.observe(frame, A6)
    state.take_away(40)
    assert point_identities([20, 39, 40, 50], state) == [
        (A6, "carried"),
        (A6, "carried"),
        (None, "no_number"),
        (None, "no_number"),
    ]
