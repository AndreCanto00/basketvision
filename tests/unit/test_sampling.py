from __future__ import annotations

import re

import pytest

from basketvision.video.sampling import (
    FramePoint,
    FrameSamplingError,
    frame_selection_expression,
    select_frame_points,
)


def test_selects_first_frame_at_or_after_each_target_and_stops_at_boundary() -> None:
    times = [0.0, 0.04, 0.96, 1.04, 1.96, 2.04, 2.96, 3.0]
    points = [
        FramePoint(
            decode_index=index,
            pts=index,
            pts_time_sec=time,
            source_time_sec=time,
        )
        for index, time in enumerate(times)
    ]

    selected = select_frame_points(points, duration_sec=3.0, every_sec=1.0)

    assert [target for target, _ in selected] == [0.0, 1.0, 2.0]
    assert [point.decode_index for _, point in selected] == [0, 3, 5]
    assert [point.source_time_sec for _, point in selected] == [0.0, 1.04, 2.04]


@pytest.mark.parametrize("every_sec", [0.0, -1.0, float("inf"), float("nan")])
def test_rejects_invalid_sampling_interval(every_sec: float) -> None:
    points = [FramePoint(0, 0, 0.0, 0.0)]

    with pytest.raises(FrameSamplingError, match="finite number greater than zero"):
        select_frame_points(points, duration_sec=1.0, every_sec=every_sec)


def test_rejects_interval_that_maps_two_targets_to_one_observed_frame() -> None:
    points = [
        FramePoint(0, 0, 0.0, 0.0),
        FramePoint(1, 10, 1.0, 1.0),
    ]

    with pytest.raises(FrameSamplingError, match="multiple targets"):
        select_frame_points(points, duration_sec=1.0, every_sec=0.25)


def test_frame_selection_expression_is_balanced_and_complete() -> None:
    indices = list(range(0, 3000, 3))
    expression = frame_selection_expression(indices)

    depth = maximum = 0
    for character in expression:
        depth += {"(": 1, ")": -1}.get(character, 0)
        maximum = max(maximum, depth)
    assert depth == 0
    assert maximum <= 12  # eq() parentheses + ceil(log2(1000)) = 11
    assert [int(term) for term in re.findall(r"eq\(n\\,(\d+)\)", expression)] == (
        indices
    )
    assert frame_selection_expression([7]) == "eq(n\\,7)"
