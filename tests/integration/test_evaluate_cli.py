from __future__ import annotations

import json
from pathlib import Path

from basketvision.annotation.schema import GroundTruthManifest
from basketvision.cli import main
from basketvision.events.schema import EventsManifest

SOURCE = {"id": "vid123", "path": "data/raw/game.mp4", "duration_sec": 200.0}


def _event(event_id: str, status: str, anchor: float) -> dict:
    made = status == "made"
    return {
        "id": event_id,
        "status": status,
        "segment_id": "segment_01",
        "candidate_id": f"cand_{event_id[-4:]}",
        "rim_crossing_sec": anchor if made else None,
        "anchor_sec": anchor,
        "anchor_type": "observed_rim_crossing"
        if made
        else "closest_observed_rim_approach",
        "event_score": None if status == "uncertain" else 0.8,
        "reasons": ["above_rim"],
        "evidence": [],
        "provenance": [{"stage": "test"}],
        "clip": {"start_sec": anchor - 8, "end_sec": anchor + 4},
        "review_reason": "lost" if status == "uncertain" else None,
    }


def _write_inputs(tmp_path: Path, source_id: str = "vid123") -> tuple[Path, Path]:
    events = EventsManifest.model_validate(
        {
            "source_video": {**SOURCE, "id": source_id},
            "run": {
                "id": "run_test",
                "created_at_utc": "2026-10-13T00:00:00+00:00",
                "config_snapshot": "config_snapshot.yaml",
                "inputs": [{"path": "shots.json", "sha256": "b" * 64}],
            },
            "events": [
                _event("ev_0001", "made", 19.5),
                _event("ev_0002", "missed", 44.2),
                _event("ev_0003", "made", 55.0),
            ],
        }
    )
    pred = tmp_path / "events.json"
    pred.write_text(events.model_dump_json())
    truth = GroundTruthManifest.model_validate(
        {
            "selection_mode": "short_video_pilot",
            "source_video": SOURCE,
            "segments": [
                {
                    "id": "segment_01",
                    "start_sec": 4.0,
                    "end_sec": 64.0,
                    "difficulty": "easy",
                }
            ],
            "annotations": [
                {
                    "event_id": "event_0001",
                    "segment_id": "segment_01",
                    "label": "made",
                    "shot_release_sec": 18.0,
                    "rim_crossing_sec": 19.0,
                    "anchor_sec": 19.0,
                    "annotator": "t",
                },
                {
                    "event_id": "event_0002",
                    "segment_id": "segment_01",
                    "label": "missed",
                    "shot_release_sec": 42.0,
                    "anchor_sec": 44.0,
                    "annotator": "t",
                },
            ],
            "segment_reviews": [
                {"segment_id": "segment_01", "reviewer": "t", "completed": True}
            ],
        }
    )
    gt = tmp_path / "ground_truth.json"
    gt.write_text(truth.model_dump_json())
    return pred, gt


def test_evaluate_cli_writes_json_and_markdown(tmp_path: Path) -> None:
    pred, gt = _write_inputs(tmp_path)
    out = tmp_path / "eval" / "evaluation.json"
    argv = ["evaluate", "--pred", str(pred), "--gt", str(gt), "--out", str(out)]

    assert main(argv) == 0

    payload = json.loads(out.read_text())
    made = payload["result"]["made"]
    assert (made["tp"], made["fp"], made["fn"]) == (1, 1, 0)
    assert made["precision"]["value"] == 0.5 and made["recall"]["value"] == 1.0
    assert made["false_positives"][0]["pred_event_id"] == "ev_0003"
    assert payload["config"]["match_tolerance_sec"] == 3.0
    assert payload["inputs"]["pred_run_id"] == "run_test"
    assert payload["result"]["confusion"]["table"]["missed"]["missed"] == 1
    assert payload["result"]["confusion"]["table"]["none"]["made"] == 1
    report = (tmp_path / "eval" / "evaluation.md").read_text()
    assert "| FP | ev_0003 |" in report and "Matching strategy" in report
    assert main(argv) == 2  # refuses to overwrite


def test_evaluate_refuses_a_different_video(tmp_path: Path) -> None:
    pred, gt = _write_inputs(tmp_path, source_id="other")
    out = tmp_path / "evaluation.json"
    assert (
        main(["evaluate", "--pred", str(pred), "--gt", str(gt), "--out", str(out)]) == 2
    )
    assert not out.exists()
