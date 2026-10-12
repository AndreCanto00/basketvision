from __future__ import annotations

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest


def _write_report(path: Path, *, duration_sec: float) -> None:
    path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "source_video": {
                    "id": "test-source",
                    "path": str(path.parent / "video.mp4"),
                    "duration_sec": duration_sec,
                },
                "probe": {
                    "video_stream": {"width_px": 320, "height_px": 240}
                },
            }
        ),
        encoding="utf-8",
    )


def test_annotation_app_saves_one_minute_short_video_pilot(
    tmp_path: Path,
    monkeypatch,
) -> None:
    report = tmp_path / "video_report.json"
    _write_report(report, duration_sec=175.0)
    monkeypatch.setenv("BASKETVISION_VIDEO_REPORT", str(report))
    monkeypatch.setenv("BASKETVISION_FRAMES_DIR", str(tmp_path / "frames"))
    monkeypatch.setenv(
        "BASKETVISION_SEGMENTS_PATH",
        str(tmp_path / "annotations" / "segments.json"),
    )
    monkeypatch.setenv(
        "BASKETVISION_EXTRACTED_SEGMENTS_DIR",
        str(tmp_path / "extracted"),
    )
    monkeypatch.setenv(
        "BASKETVISION_GROUND_TRUTH_PATH",
        str(tmp_path / "annotations" / "ground_truth.json"),
    )

    app_path = Path(__file__).parents[2] / "apps" / "annotation_app.py"
    app = AppTest.from_file(str(app_path), default_timeout=10).run()

    assert not app.exception
    assert app.title[0].value == "BasketVision — Segmenti e ground truth"
    assert any("Modalità pilota" in warning.value for warning in app.warning)
    assert any("Nessun segmento" in info.value for info in app.info)

    app.text_input[0].set_value("pilot")
    app.selectbox[1].select("medium")
    app.number_input[0].set_value(60.0)
    app.number_input[1].set_value(120.0)
    app.button[0].click()
    app.run()

    manifest_path = tmp_path / "annotations" / "segments.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "1.1"
    assert manifest["selection_mode"] == "short_video_pilot"
    assert len(manifest["segments"]) == 1
    assert app.success[0].value == "Selezione pilota completa: un segmento salvato."


def test_annotation_app_saves_three_valid_segments(
    tmp_path: Path,
    monkeypatch,
) -> None:
    report = tmp_path / "video_report.json"
    segments_path = tmp_path / "annotations" / "segments.json"
    ground_truth_path = tmp_path / "annotations" / "ground_truth.json"
    _write_report(report, duration_sec=900.0)
    monkeypatch.setenv("BASKETVISION_VIDEO_REPORT", str(report))
    monkeypatch.setenv("BASKETVISION_FRAMES_DIR", str(tmp_path / "frames"))
    monkeypatch.setenv("BASKETVISION_SEGMENTS_PATH", str(segments_path))
    monkeypatch.setenv(
        "BASKETVISION_EXTRACTED_SEGMENTS_DIR",
        str(tmp_path / "extracted"),
    )
    monkeypatch.setenv(
        "BASKETVISION_GROUND_TRUTH_PATH",
        str(ground_truth_path),
    )

    app_path = Path(__file__).parents[2] / "apps" / "annotation_app.py"
    app = AppTest.from_file(str(app_path), default_timeout=10).run()

    selections = [
        ("easy", "easy", 0.0, 120.0),
        ("medium", "medium", 180.0, 300.0),
        ("hard", "hard", 360.0, 480.0),
    ]
    for segment_id, difficulty, start_sec, end_sec in selections:
        app.text_input[0].set_value(segment_id)
        app.selectbox[1].select(difficulty)
        app.number_input[0].set_value(start_sec)
        app.number_input[1].set_value(end_sec)
        app.button[0].click()
        app.run()

    manifest = json.loads(segments_path.read_text(encoding="utf-8"))
    assert [segment["id"] for segment in manifest["segments"]] == [
        "easy",
        "medium",
        "hard",
    ]
    assert app.success[0].value == "Selezione completa: easy, medium e hard."


def test_annotation_app_loads_ground_truth_editor_for_extracted_segment(
    tmp_path: Path,
    monkeypatch,
) -> None:
    report = tmp_path / "video_report.json"
    segments_path = tmp_path / "annotations" / "segments.json"
    ground_truth_path = tmp_path / "annotations" / "ground_truth.json"
    extracted = tmp_path / "extracted"
    extracted.mkdir()
    _write_report(report, duration_sec=175.0)
    segments_path.parent.mkdir()
    segments_path.write_text(
        json.dumps(
            {
                "schema_version": "1.1",
                "selection_mode": "short_video_pilot",
                "source_video": {
                    "id": "test-source",
                    "path": str(tmp_path / "video.mp4"),
                    "duration_sec": 175.0,
                },
                "segments": [
                    {
                        "id": "segment_01",
                        "start_sec": 4.0,
                        "end_sec": 64.0,
                        "difficulty": "easy",
                        "notes": "",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (extracted / "segment_01.mp4").write_bytes(b"test-placeholder")
    (extracted / "segments_manifest.json").write_text(
        json.dumps(
            {
                "source_video": {"id": "test-source"},
                "segments": [
                    {
                        "id": "segment_01",
                        "source_start_sec": 4.0,
                        "source_end_sec": 64.0,
                        "output": {"path": "segment_01.mp4"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("BASKETVISION_VIDEO_REPORT", str(report))
    monkeypatch.setenv("BASKETVISION_FRAMES_DIR", str(tmp_path / "frames"))
    monkeypatch.setenv("BASKETVISION_SEGMENTS_PATH", str(segments_path))
    monkeypatch.setenv("BASKETVISION_EXTRACTED_SEGMENTS_DIR", str(extracted))
    monkeypatch.setenv(
        "BASKETVISION_GROUND_TRUTH_PATH",
        str(ground_truth_path),
    )

    app_path = Path(__file__).parents[2] / "apps" / "annotation_app.py"
    app = AppTest.from_file(str(app_path), default_timeout=10).run()

    assert not app.exception
    assert any(item.value == "Annotazione ground truth" for item in app.header)
    assert any("Nessuna annotazione" in item.value for item in app.info)

    app.text_input[2].set_value("0.500")
    app.text_input[3].set_value("1.000")
    app.text_input[4].set_value("")
    app.checkbox[0].check()
    app.button[5].click()
    app.run()

    saved = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    assert saved["annotations"] == [
        {
            "event_id": "event_0001",
            "segment_id": "segment_01",
            "label": "made",
            "shot_release_sec": 4.5,
            "rim_crossing_sec": 5.0,
            "anchor_sec": 5.0,
            "annotator": "user",
            "notes": "",
            "reviewed": True,
            "observability": "evaluable",
        }
    ]

    app.checkbox[1].check()
    app.button[6].click()
    app.run()

    completed = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    assert completed["segment_reviews"][0]["completed"] is True
    assert any("Ground truth completa" in item.value for item in app.success)
