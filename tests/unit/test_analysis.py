from __future__ import annotations

import pytest

from basketvision.models.analysis import (
    BallDetection,
    FrameBalls,
    confidence_bands,
    iou,
    multi_ball_excess,
    static_clusters,
    subsample,
    window_coverage,
)
from basketvision.video.decode import range_selection_expression
from basketvision.video.sampling import FrameSamplingError


def _frame(time_sec: float, *balls: tuple[float, tuple[int, int, int, int]]):
    return FrameBalls(time_sec, tuple(BallDetection(c, box) for c, box in balls))


FIXED = (100, 100, 120, 120)


def test_iou_basic_cases() -> None:
    assert iou(FIXED, FIXED) == 1.0
    assert iou(FIXED, (200, 200, 210, 210)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_confidence_bands_count_frames_and_detections() -> None:
    frames = [
        _frame(0.0, (0.9, FIXED), (0.2, (0, 0, 5, 5))),
        _frame(0.5, (0.4, FIXED)),
        _frame(1.0),
    ]
    rows = confidence_bands(frames, [0.15, 0.5])

    assert rows[0] == {
        "min_confidence": 0.15,
        "frames_with_ball": 2,
        "frames_with_ball_ratio": pytest.approx(2 / 3),
        "detections": 3,
    }
    assert rows[1]["frames_with_ball"] == 1
    assert rows[1]["detections"] == 1


def test_multi_ball_excess_is_k_minus_one_per_frame() -> None:
    frames = [
        _frame(0.0, (0.9, FIXED), (0.5, (0, 0, 5, 5)), (0.4, (9, 9, 12, 12))),
        _frame(0.5, (0.9, FIXED), (0.1, (0, 0, 5, 5))),
    ]
    result = multi_ball_excess(frames, min_confidence=0.3)

    assert result["detections"] == 4
    assert result["frames_with_multiple"] == 1
    assert result["excess_detections_lower_bound"] == 2


def test_static_clusters_find_fixed_boxes_but_not_moving_balls() -> None:
    frames = [
        _frame(
            t / 2,
            (0.4, FIXED),
            (0.8, (300 + 40 * t, 50, 320 + 40 * t, 70)),
        )
        for t in range(10)
    ]
    clusters = static_clusters(
        frames,
        min_iou=0.5,
        max_gap_sec=1.5,
        min_duration_sec=2.0,
        max_center_shift_px=20,
    )

    assert len(clusters) == 1
    assert clusters[0].anchor_box == FIXED
    assert clusters[0].detections == 10
    assert clusters[0].duration_sec == pytest.approx(4.5)


def test_static_clusters_ignore_a_ball_that_only_revisits_a_position() -> None:
    frames = [
        _frame(t / 10, (0.8, FIXED) if t % 8 == 0 else (0.8, (400, 400, 420, 420)))
        for t in range(41)
    ]
    loose = static_clusters(
        frames, min_iou=0.5, max_gap_sec=1.5, min_duration_sec=2.0,
        max_center_shift_px=20,
    )  # fmt: skip
    strict = static_clusters(
        frames, min_iou=0.5, max_gap_sec=1.5, min_duration_sec=2.0,
        max_center_shift_px=20, min_fill_ratio=0.5,
    )  # fmt: skip

    assert any(c.anchor_box == FIXED for c in loose)
    assert all(c.anchor_box != FIXED for c in strict)


def test_static_clusters_split_on_long_gaps() -> None:
    frames = [_frame(t, (0.4, FIXED)) for t in (0.0, 1.0, 2.0, 10.0, 11.0)]
    clusters = static_clusters(
        frames,
        min_iou=0.5,
        max_gap_sec=1.5,
        min_duration_sec=2.0,
        max_center_shift_px=20,
    )

    assert [(c.first_sec, c.last_sec) for c in clusters] == [(0.0, 2.0)]


def test_window_coverage_reports_ratio_and_longest_gap() -> None:
    frames = [
        _frame(0.0),
        _frame(0.5, (0.9, (1, 1, 5, 5))),
        _frame(1.0, (0.9, (1, 1, 5, 5))),
        _frame(1.5),
        _frame(2.0),
        _frame(2.5, (0.2, (1, 1, 5, 5))),
    ]
    result = window_coverage(frames, 0.0, 3.0, min_confidence=0.3)

    assert result["frames"] == 6
    assert result["frames_with_ball"] == 2
    assert result["longest_gap_without_ball_sec"] == pytest.approx(2.0)
    assert (result["first_ball_sec"], result["last_ball_sec"]) == (0.5, 1.0)


def test_window_coverage_ignores_excluded_static_boxes() -> None:
    frames = [_frame(t / 10, (0.9, FIXED)) for t in range(10)]
    result = window_coverage(frames, 0.0, 1.0, min_confidence=0.3, exclude=[FIXED])

    assert result["frames_with_ball"] == 0
    assert result["longest_gap_without_ball_sec"] == pytest.approx(1.0)


def test_subsample_emulates_lower_rates() -> None:
    frames = [_frame(t / 30) for t in range(31)]

    assert len(subsample(frames, 10)) == 11
    assert len(subsample(frames, 30)) == 31
    assert [round(f.time_sec, 3) for f in subsample(frames, 2)] == [0.0, 0.5, 1.0]


def test_range_selection_expression_collapses_runs() -> None:
    assert range_selection_expression([3]) == "eq(n\\,3)"
    assert range_selection_expression([1, 2, 3, 7]) == (
        "(between(n\\,1\\,3)+eq(n\\,7))"
    )
    with pytest.raises(FrameSamplingError, match="strictly increasing"):
        range_selection_expression([2, 2])
