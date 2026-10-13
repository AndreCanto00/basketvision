from __future__ import annotations

import pytest

from basketvision.events.shot_rules import (
    DEFAULT_SHOT_RULES_CONFIG,
    Sample,
    classify,
    load_shot_rules_config,
)

CONFIG = load_shot_rules_config(DEFAULT_SHOT_RULES_CONFIG)
DT = 1 / 30


def _samples(path, status="observed", start=0.0) -> list[Sample]:
    """``path``: (dx, dy) per frame in rim widths, or None for a missing ball."""
    return [
        Sample(
            time_sec=start + i * DT,
            status="missing" if point is None else status,
            offset=point,
        )
        for i, point in enumerate(path)
    ]


def _line(a, b, n):
    return [
        (a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n)
    ]


def test_clean_swish_is_made_with_reasons_and_crossing_time() -> None:
    path = _line((-3, -2), (0.05, -0.1), 20) + _line((0.05, -0.1), (0.15, 3.0), 15)
    result = classify(_samples(path), CONFIG)

    assert result["decision"] == "made"
    assert result["reasons"] == [
        "above_rim",
        "entered_rim_zone",
        "crossed_through_rim",
        "exit_through_net",
    ]
    assert abs(result["crossing_dx_widths"]) < 0.1
    assert 20 * DT <= result["rim_height_crossing_sec"] <= 21 * DT
    assert 0.9 <= result["score"] <= 1.0
    assert result["score_components"]["coverage"] == 1.0


def test_rim_bounce_then_falling_outside_is_missed() -> None:
    path = (
        _line((3, -2), (0.3, -0.4), 15)  # approach from the right, above
        + _line((0.3, -0.4), (0.4, -1.6), 10)  # bounces up off the rim
        + _line((0.4, -1.6), (0.9, 0.5), 15)  # comes down outside the rim
        + _line((0.9, 0.5), (1.1, 3.5), 10)  # falls beside the net
    )
    result = classify(_samples(path), CONFIG)

    assert result["decision"] == "missed"
    assert {"bounced_up", "crossed_outside_rim", "exit_outside_net"} <= set(
        result["reasons"]
    )
    assert result["bounce_rise_widths"] >= 1.0


def test_bounce_out_without_any_crossing_is_missed() -> None:
    path = _line((2, -2), (0.2, -0.3), 15) + _line((0.2, -0.3), (2.5, -2.5), 15)
    result = classify(_samples(path), CONFIG)

    assert result["decision"] == "missed"
    assert "bounced_out" in result["reasons"]


def test_ball_never_above_the_rim_is_not_a_shot() -> None:
    path = _line((1.0, 3.0), (-1.0, 2.0), 30)  # play under the basket
    result = classify(_samples(path), CONFIG)

    assert result["decision"] == "not_a_shot"
    assert result["reasons"] == ["never_above_rim"]
    assert result["score"] is None


def test_ball_lost_at_the_rim_is_uncertain() -> None:
    path = _line((-3, -2), (-0.3, -0.5), 20) + [None] * 30
    result = classify(_samples(path), CONFIG)

    assert result["decision"] == "uncertain"
    assert "lost_at_rim" in result["reasons"]


def test_through_the_rim_but_exit_unseen_is_uncertain() -> None:
    path = _line((-3, -2), (0.0, -0.1), 20) + [(0.05, 0.2)] + [None] * 30
    result = classify(_samples(path), CONFIG)

    assert result["decision"] == "uncertain"
    assert result["reasons"][-2:] == ["crossed_through_rim", "exit_unseen"]


def test_interpolated_positions_are_never_evidence() -> None:
    path = _line((-3, -2), (0.05, -0.1), 20) + _line((0.05, -0.1), (0.15, 3.0), 15)
    samples = _samples(path)
    # The crossing and the exit are only interpolated: not evidence.
    samples = samples[:18] + [
        Sample(s.time_sec, "interpolated", s.offset) for s in samples[18:]
    ]
    result = classify(samples, CONFIG)
    assert result["decision"] == "uncertain"
    assert result["rim_height_crossing_sec"] is None


def test_floor_bounce_below_the_net_is_not_a_rim_bounce() -> None:
    path = (
        _line((-3, -2), (0.05, -0.1), 20)
        + _line((0.05, -0.1), (0.2, 4.5), 15)
        + _line((0.2, 4.5), (0.2, 3.0), 5)  # bounces up off the floor
    )
    result = classify(_samples(path), CONFIG)
    assert result["decision"] == "made"
    assert result["bounce_rise_widths"] == pytest.approx(0.0)


def test_ball_above_but_never_near_the_rim_is_uncertain() -> None:
    path = _line((-5, -3), (-2.5, -0.5), 30)  # e.g. an airball or a high pass
    result = classify(_samples(path), CONFIG)
    assert result["decision"] == "uncertain"
    assert result["reasons"] == ["above_rim", "no_rim_zone_entry"]
