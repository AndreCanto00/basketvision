from __future__ import annotations

from pathlib import Path

import pytest

from basketvision.annotation.schema import GroundTruthManifest
from basketvision.config import ConfigError
from basketvision.players.probe import (
    SHOT_WINDOWS,
    WHOLE_VIDEO,
    ProbeAnalysisConfig,
    intersection_over_smaller,
    load_player_probe_config,
    quantiles,
    select_probe_frames,
    shot_windows,
    summarize,
)
from basketvision.players.probe_run import evenly_by_height
from basketvision.video.sampling import FramePoint

REPO_CONFIG = Path(__file__).parents[2] / "configs" / "player_probe.yaml"
ANALYSIS = ProbeAnalysisConfig(
    confidence_bands=[0.15, 0.3, 0.5],
    count_confidence=0.3,
    number_in_player_min_ios=0.9,
    number_height_thresholds_px=[16, 24],
)


def _truth(*annotations: dict) -> GroundTruthManifest:
    return GroundTruthManifest.model_validate(
        {
            "selection_mode": "short_video_pilot",
            "source_video": {"id": "v", "path": "v.mp4", "duration_sec": 20.0},
            "segments": [
                {"id": "s", "start_sec": 0.0, "end_sec": 20.0, "difficulty": "easy"}
            ],
            "annotations": [
                {"segment_id": "s", "annotator": "t", "notes": "n"} | a
                for a in annotations
            ],
        }
    )


def _det(name: str, box: list[int], confidence: float = 0.8) -> dict:
    return {
        "class_id": 0,
        "class_name": name,
        "detection_confidence": confidence,
        "bbox_xyxy": box,
    }


def test_repository_config_loads() -> None:
    config = load_player_probe_config(REPO_CONFIG)
    assert config.detection.model == "basketball_rfdetr_v13"
    assert "number" in config.detection.classes


def test_config_rejects_counts_below_floor(tmp_path: Path) -> None:
    text = REPO_CONFIG.read_text().replace(
        "count_confidence: 0.3", "count_confidence: 0.1"
    )
    path = tmp_path / "probe.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError, match="count_confidence"):
        load_player_probe_config(path)


def test_shot_windows_start_before_release_or_anchor() -> None:
    truth = _truth(
        {"event_id": "b", "label": "missed", "shot_release_sec": 9.0,
         "anchor_sec": 10.0},
        {"event_id": "a", "label": "made", "shot_release_sec": None,
         "rim_crossing_sec": 1.0, "anchor_sec": 1.0},
        {"event_id": "c", "label": "made", "shot_release_sec": 19.0,
         "rim_crossing_sec": 19.8, "anchor_sec": 19.8},
    )  # fmt: skip
    windows = shot_windows(
        truth, pre_release_sec=2.0, post_anchor_sec=1.0, duration_sec=20.0
    )
    assert [(w.event_id, w.start_sec, w.end_sec) for w in windows] == [
        ("a", 0.0, 2.0),  # no release: from the anchor, clipped at 0
        ("b", 7.0, 11.0),
        ("c", 17.0, 20.0),  # clipped at the video end
    ]


def test_select_probe_frames_unions_sample_and_windows() -> None:
    timeline = [
        FramePoint(
            decode_index=i, pts=i, pts_time_sec=i * 0.25, source_time_sec=i * 0.25
        )
        for i in range(20)
    ]  # 0.00 … 4.75 s
    truth = _truth(
        {"event_id": "e", "label": "made", "shot_release_sec": 2.5,
         "rim_crossing_sec": 3.0, "anchor_sec": 3.0},
    )  # fmt: skip
    windows = shot_windows(
        truth, pre_release_sec=0.5, post_anchor_sec=0.0, duration_sec=5.0
    )
    frames = select_probe_frames(
        timeline, duration_sec=5.0, every_sec=1.0, windows=windows
    )
    times = [f.point.source_time_sec for f in frames]
    assert times == [0.0, 1.0, 2.0, 2.25, 2.5, 2.75, 3.0, 4.0]
    tagged = {f.point.source_time_sec: f for f in frames}
    assert tagged[2.0].sets == [WHOLE_VIDEO, SHOT_WINDOWS]
    assert tagged[2.25].sets == [SHOT_WINDOWS] and tagged[2.25].shot_event_id == "e"
    assert tagged[4.0].shot_event_id is None


def test_intersection_over_smaller() -> None:
    player = [0, 0, 100, 200]
    assert intersection_over_smaller([10, 20, 30, 50], player) == 1.0
    assert intersection_over_smaller([90, 0, 110, 10], player) == pytest.approx(0.5)
    assert intersection_over_smaller([200, 0, 210, 10], player) == 0.0


def test_quantiles_nearest_rank() -> None:
    assert quantiles([]) is None
    q = quantiles([float(v) for v in range(11)])
    assert q == {"min": 0.0, "p10": 1.0, "p50": 5.0, "p90": 9.0, "max": 10.0}


def test_summarize_counts_players_numbers_and_ownership() -> None:
    records = [
        {
            "detections": [
                _det("player", [0, 0, 100, 250]),
                _det("player-jump-shot", [200, 0, 300, 240]),
                _det("referee", [400, 0, 480, 230]),
                _det("number", [30, 60, 50, 90]),  # 30 px, inside player 1
                _det("number", [600, 60, 610, 80]),  # 20 px, outside every player
                _det("number", [230, 60, 240, 70], confidence=0.2),  # below counts
                _det("player", [700, 0, 760, 100], confidence=0.2),
            ]
        },
        {"detections": [_det("player", [0, 0, 90, 220])]},
    ]
    summary = summarize(records, ANALYSIS)
    assert summary["frames"] == 2
    assert summary["players_per_frame"]["histogram"] == {1: 1, 2: 1}
    assert summary["referees_per_frame"]["histogram"] == {0: 1, 1: 1}
    numbers = summary["numbers"]
    assert numbers["counted"] == 2 and numbers["frames_with_number"] == 1
    assert numbers["height_px"]["max"] == 30
    assert numbers["share_at_least_height_px"] == {"16": 1.0, "24": 0.5}
    assert numbers["inside_a_player_box"] == 1
    assert numbers["inside_a_player_box_share"] == 0.5
    assert numbers["players_with_a_number"] == 1
    assert numbers["players_with_a_number_share"] == pytest.approx(1 / 3)
    player = summary["per_class"]["player"]
    assert player["detections_above_floor"] == 3
    assert player["detections_counted"] == 2
    assert player["confidence_bands"] == {"0.15-0.3": 1, "0.3-0.5": 0, ">=0.5": 2}
    assert player["height_px_counted"]["max"] == 250


def test_summarize_without_numbers_reports_null_shares() -> None:
    numbers = summarize([{"detections": []}], ANALYSIS)["numbers"]
    assert numbers["height_px"] is None
    assert numbers["inside_a_player_box_share"] is None
    assert numbers["share_at_least_height_px"] == {"16": None, "24": None}


def test_evenly_by_height_spans_smallest_to_largest() -> None:
    items = [
        {"key": (i, 0), "bbox_xyxy": [0, 0, 5, h]}
        for i, h in enumerate(range(10, 110, 10))
    ]
    picked = evenly_by_height(items, 3)
    assert [p["bbox_xyxy"][3] for p in picked] == [10, 50, 100]
    assert len(evenly_by_height(items, 50)) == 10
