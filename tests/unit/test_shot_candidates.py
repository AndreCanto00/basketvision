from __future__ import annotations

from itertools import pairwise

import pytest

from basketvision.events.shot_candidates import (
    DEFAULT_SHOT_CANDIDATES_CONFIG,
    FrameState,
    ShotCandidatesConfig,
    find_candidates,
    load_shot_candidates_config,
    match_ground_truth,
    rim_offset,
)

DT = 0.05
HOOP = (1000.0, 300.0, 1100.0, 400.0)  # rim width 100 px; rim point (1050, 325)
CONFIG = ShotCandidatesConfig(
    schema_version="1.0",
    rim_y_fraction=0.25,
    near_radius_widths=3.0,
    approach_radius_widths=6.0,
    approach_lookback_sec=0.2,
    approach_min_drop_widths=0.3,
    lost_radius_widths=3.0,
    lost_min_missing_sec=0.2,
    merge_gap_sec=1.0,
    pre_sec=1.5,
    post_sec=1.5,
    uncertain_ball_missing_fraction=0.5,
    uncertain_hoop_unknown_fraction=0.5,
    match_tolerance_sec=1.0,
    clip_width_px=320,
)


def _ball(x: float, y: float) -> tuple[float, float, float, float]:
    return (x - 10, y - 10, x + 10, y + 10)


def _frames(positions, hoop=HOOP, start=0.0) -> list[FrameState]:
    """``positions``: per frame (x, y) ball centre in px, or None (missing)."""
    frames = []
    for i, position in enumerate(positions):
        frames.append(
            FrameState(
                decode_index=i,
                time_sec=round(start + i * DT, 4),
                hoop_status="propagated" if hoop else "unknown",
                hoop_box=hoop,
                hoop_side="right" if hoop else None,
                ball_status="observed" if position else "missing",
                ball_box=_ball(*position) if position else None,
                ball_track_id=1 if position else None,
            )
        )
    return frames


def _far(n: int) -> list[tuple[float, float]]:
    return [(200.0, 900.0)] * n  # ~10 rim widths away, below the rim


def _shot(n: int = 30) -> list[tuple[float, float]]:
    # From 8 widths left and 3 above, straight into the rim point, then down.
    path = [(250 + 800 * k / n, 25 + 300 * k / n) for k in range(n)]
    return path + [(1050.0, 325 + 20 * k) for k in range(10)]


def _run(positions, **kwargs):
    frames = _frames(positions, **kwargs)
    end = frames[-1].time_sec + DT
    return find_candidates(frames, CONFIG, start_sec=0.0, end_sec=end)


def test_rim_offset_is_in_rim_widths() -> None:
    (frame,) = _frames([(1150.0, 125.0)])
    assert rim_offset(frame, CONFIG) == pytest.approx((1.0, -2.0))


def test_shot_from_above_gives_one_candidate_with_both_triggers() -> None:
    positions = _far(60) + _shot() + _far(60)
    result = _run(positions)

    (candidate,) = result["candidates"]
    assert set(candidate["triggers"]) >= {"near_rim", "approach_from_above"}
    assert candidate["closest_distance_widths"] == pytest.approx(0.0, abs=0.05)
    assert candidate["ball_above_rim_sec"] > 0 and candidate["ball_below_rim_sec"] > 0
    first = candidate["first_trigger_sec"]
    assert candidate["start_sec"] == pytest.approx(first - CONFIG.pre_sec)
    assert not candidate["uncertain"]


def test_approach_needs_a_real_drop_in_distance() -> None:
    # Hovering 4 widths above the rim (no approach, not near): no trigger.
    result = _run([(1050.0, -75.0)] * 40)
    assert result["candidates"] == []


def test_ball_lost_next_to_the_rim_is_a_candidate() -> None:
    positions = _far(40) + [(1150.0, 450.0)] + [None] * 10 + _far(40)
    result = _run(positions)

    (candidate,) = result["candidates"]
    assert "lost_near_rim" in candidate["triggers"]


def test_short_missing_gap_does_not_trigger_lost() -> None:
    positions = [*_far(40), (1350.0, 700.0), None, (1350.0, 700.0), *_far(40)]
    # 3.0 widths right and ~3.75 below: outside lost/near radii anyway.
    assert _run(positions)["candidates"] == []
    positions = [*_far(40), (1150.0, 450.0), None, (1150.0, 450.0), *_far(40)]
    (candidate,) = _run(positions)["candidates"]
    assert "lost_near_rim" not in candidate["triggers"]  # 0.1 s < 0.2 s


def test_unknown_hoop_cannot_trigger() -> None:
    result = _run(_far(20) + _shot() + _far(20), hoop=None)
    assert result["candidates"] == []
    assert all(f["offset_widths"] is None for f in result["frames"])


def test_contiguous_triggers_merge_distinct_groups_split_without_overlap() -> None:
    # Two shots 1.5 s apart (> merge gap, < pre + post padding), one 10 s later.
    positions = _shot() + _far(30) + _shot() + _far(200) + _shot() + _far(60)
    result = _run(positions)
    candidates = result["candidates"]

    assert len(candidates) == 3
    for a, b in pairwise(candidates):
        assert a["end_sec"] <= b["start_sec"]
        assert a["last_trigger_sec"] < a["end_sec"] <= b["first_trigger_sec"]
    assert candidates[0]["end_sec"] == candidates[1]["start_sec"]  # split point
    assert candidates[0]["start_sec"] == 0.0  # clipped to the run
    assert [c["candidate_id"] for c in candidates] == [
        "cand_0001",
        "cand_0002",
        "cand_0003",
    ]


def test_mostly_missing_ball_is_flagged_uncertain() -> None:
    positions = _far(40) + [None] * 40 + [(1100.0, 400.0)] * 3 + [None] * 40
    positions += _far(40)
    (candidate,) = _run(positions)["candidates"]
    assert candidate["uncertain"]
    assert candidate["uncertain_reasons"] == ["ball_missing"]


def test_frames_must_be_time_ordered() -> None:
    frames = _frames([(0.0, 0.0), (0.0, 0.0)])
    with pytest.raises(ValueError, match="increasing"):
        find_candidates(list(reversed(frames)), CONFIG, start_sec=0, end_sec=1)


def test_ground_truth_matching_uses_tolerance() -> None:
    candidates = [
        {"candidate_id": "cand_0001", "start_sec": 10.0, "end_sec": 14.0},
        {"candidate_id": "cand_0002", "start_sec": 30.0, "end_sec": 33.0},
    ]
    events = [
        {
            "event_id": "e1",
            "label": "made",
            "shot_release_sec": 14.5,
            "rim_crossing_sec": 15.0,
            "anchor_sec": 15.0,
        },
        {
            "event_id": "e2",
            "label": "missed",
            "shot_release_sec": None,
            "rim_crossing_sec": None,
            "anchor_sec": 50.0,
        },
    ]
    match = match_ground_truth(candidates, events, tolerance_sec=1.0)

    assert [r["candidates"] for r in match["events"]] == [["cand_0001"], []]
    assert match["events_covered"] == 1
    assert match["candidates_without_event"] == ["cand_0002"]


def test_repository_config_is_valid() -> None:
    config = load_shot_candidates_config(DEFAULT_SHOT_CANDIDATES_CONFIG)
    assert config.near_radius_widths <= config.approach_radius_widths
