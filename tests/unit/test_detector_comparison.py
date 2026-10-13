from __future__ import annotations

import pytest

from basketvision.evaluation.detector_comparison import (
    ball_coverage,
    frame_alignment,
    jump_shot_vs_releases,
    rim_vs_hoop,
)


def _det(name: str, conf: float, box=(0, 0, 10, 10)) -> dict:
    return {"class_name": name, "detection_confidence": conf, "bbox_xyxy": list(box)}


def _payload(dets_per_frame, dt=0.1) -> dict:
    return {
        "frames": [
            {"decode_index": i, "source_time_sec": round(i * dt, 3), "detections": d}
            for i, d in enumerate(dets_per_frame)
        ]
    }


def test_ball_coverage_counts_floors_gaps_and_windows() -> None:
    frames = [
        [_det("ball", 0.6)],
        [],
        [],
        [_det("ball", 0.35)],
        [_det("ball", 0.6)] * 2,
    ]
    result = ball_coverage(_payload(frames), "ball", (0.3, 0.5), {"w": (0.25, 0.45)})

    assert result["all"]["floors"][">=0.3"]["frames_with_ball"] == 3
    assert result["all"]["floors"][">=0.5"]["frames_with_ball"] == 2
    assert result["all"]["floors"][">=0.5"]["longest_gap_sec"] == pytest.approx(0.4)
    assert result["all"]["multi_ball_frames"] == 1
    assert (
        result["w"]["frames"] == 2
        and result["w"]["floors"][">=0.3"]["frames_with_ball"] == 2
    )


def test_rim_vs_hoop_matches_by_centre_and_counts_other_states() -> None:
    hoop_box = {"x1": 100, "y1": 100, "x2": 200, "y2": 200}
    hoop = {
        "frames": [
            {"decode_index": 0, "status": "annotated", "box": hoop_box},
            {"decode_index": 1, "status": "propagated", "box": hoop_box},
            {"decode_index": 2, "status": "propagated", "box": hoop_box},
            {"decode_index": 3, "status": "not_visible", "box": None},
            {"decode_index": 4, "status": "unknown", "box": None},
        ]
    }
    frames = [
        [_det("rim", 0.8, (110, 100, 190, 130))],  # ring at the top of the box
        [_det("rim", 0.8, (600, 100, 690, 130))],  # elsewhere: unmatched
        [_det("rim", 0.1, (110, 100, 190, 130))],  # below the floor
        [_det("rim", 0.7, (300, 300, 380, 330))],
        [_det("rim", 0.7, (300, 300, 380, 330))],
    ]
    result = rim_vs_hoop(_payload(frames), hoop, "rim", 0.3)

    assert (result["hoop_box"], result["rim_found"], result["rim_matched"]) == (3, 2, 1)
    assert result["match_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert result["unmatched_rim_boxes_with_hoop"] == 1
    assert result["centre_x_error_widths"]["median"] == 0.0
    assert result["top_y_error_widths"]["median"] == 0.0
    assert (result["rim_on_not_visible"], result["rim_on_unknown"]) == (1, 1)
    assert result["rim_on_unknown_times"] == [[0.4, 0.4]]


def test_jump_shot_near_releases_and_elsewhere() -> None:
    frames = [[] for _ in range(100)]
    for i in (15, 16, 18):  # 1.5-1.8 s, release annotated at 2.0 s
        frames[i] = [_det("player-jump-shot", 0.4 + i / 100)]
    frames[80] = [_det("player-jump-shot", 0.6)]  # 8.0 s: no shot there
    result = jump_shot_vs_releases(
        _payload(frames), {"e1": 2.0}, "player-jump-shot", 0.3
    )

    (row,) = result["events"]
    assert row["frames_with_jump_shot"] == 3
    assert (row["first_sec"], row["peak_sec"]) == (1.5, 1.8)
    assert result["frames_elsewhere"] == 1 and result["elsewhere_spans"] == [[8.0, 8.0]]


def test_frame_alignment() -> None:
    a = _payload([[], []])
    assert frame_alignment(a, _payload([[], []]))
    assert not frame_alignment(a, _payload([[]]))
