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
                "probe": {"video_stream": {"width_px": 320, "height_px": 240}},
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
    app = AppTest.from_file(str(app_path), default_timeout=30).run()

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
    app = AppTest.from_file(str(app_path), default_timeout=30).run()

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
    monkeypatch.setenv("BASKETVISION_ROSTER_PATH", str(tmp_path / "roster.json"))
    monkeypatch.setenv(
        "BASKETVISION_SHOOTER_DRAFTS_PATH", str(tmp_path / "shooter_drafts.json")
    )

    app_path = Path(__file__).parents[2] / "apps" / "annotation_app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()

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
    assert saved["schema_version"] == "1.1"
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
            "shooter_reviewed": False,
            "shooter_team_id": None,
            "shooter_jersey_number": None,
        }
    ]

    app.checkbox[2].check()  # [1] is "Tiratore revisionato"
    app.button[6].click()
    app.run()

    completed = json.loads(ground_truth_path.read_text(encoding="utf-8"))
    assert completed["segment_reviews"][0]["completed"] is True
    assert any("Ground truth completa" in item.value for item in app.success)


def test_annotation_app_edits_the_roster(tmp_path: Path, monkeypatch) -> None:
    report = tmp_path / "video_report.json"
    roster_path = tmp_path / "annotations" / "roster.json"
    _write_report(report, duration_sec=175.0)
    monkeypatch.setenv("BASKETVISION_VIDEO_REPORT", str(report))
    monkeypatch.setenv("BASKETVISION_FRAMES_DIR", str(tmp_path / "frames"))
    monkeypatch.setenv(
        "BASKETVISION_SEGMENTS_PATH", str(tmp_path / "annotations" / "segments.json")
    )
    monkeypatch.setenv("BASKETVISION_EXTRACTED_SEGMENTS_DIR", str(tmp_path / "x"))
    monkeypatch.setenv(
        "BASKETVISION_GROUND_TRUTH_PATH", str(tmp_path / "annotations" / "gt.json")
    )
    monkeypatch.setenv("BASKETVISION_ROSTER_PATH", str(roster_path))

    app_path = Path(__file__).parents[2] / "apps" / "annotation_app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not app.exception
    assert any(item.value == "Roster delle squadre" for item in app.header)
    assert any("Squadre inserite: 0/2" in item.value for item in app.info)

    def form_inputs():
        # The roster form follows the segment form (one text input there).
        return app.text_input[1:]

    for team_id, name, colors, players in [
        ("home", "Casa", "bianco", "7 Anna Rossi\n00"),
        ("away", "Ospiti", "blu scuro", ""),
    ]:
        team_id_input, name_input, colors_input, _ = form_inputs()
        team_id_input.set_value(team_id)
        name_input.set_value(name)
        colors_input.set_value(colors)
        app.text_area[-1].set_value(players)
        next(b for b in app.button if b.label == "Salva squadra").click()
        app.run()
        assert not app.exception and not app.error

    saved = json.loads(roster_path.read_text(encoding="utf-8"))
    assert saved["schema_version"] == "1.0"
    assert saved["source_video"]["id"] == "test-source"
    assert [team["team_id"] for team in saved["teams"]] == ["away", "home"]
    assert saved["teams"][1]["players"] == [
        {"number": "7", "name": "Anna Rossi"},
        {"number": "00", "name": None},
    ]
    assert any("Roster completo" in item.value for item in app.success)

    # Invalid player lines are reported, nothing is written.
    before = roster_path.read_text(encoding="utf-8")
    app.selectbox(key="roster_team").select("home")
    app.run()
    app.text_area[-1].set_value("seven Anna")
    next(b for b in app.button if b.label == "Salva squadra").click()
    app.run()
    assert any("line 1" in item.value for item in app.error)
    assert roster_path.read_text(encoding="utf-8") == before


def test_annotation_app_saves_reviewed_shooter_from_draft(
    tmp_path: Path, monkeypatch
) -> None:
    report = tmp_path / "video_report.json"
    _write_report(report, duration_sec=175.0)
    source = {"id": "test-source", "path": str(tmp_path / "video.mp4"),
              "duration_sec": 175.0}  # fmt: skip
    segment = {"id": "segment_01", "start_sec": 4.0, "end_sec": 64.0,
               "difficulty": "easy", "notes": ""}  # fmt: skip
    annotations = tmp_path / "annotations"
    annotations.mkdir()
    (annotations / "segments.json").write_text(
        json.dumps({"schema_version": "1.1", "selection_mode": "short_video_pilot",
                    "source_video": source, "segments": [segment]})
    )  # fmt: skip
    extracted = tmp_path / "extracted"
    extracted.mkdir()
    (extracted / "segment_01.mp4").write_bytes(b"test-placeholder")
    (extracted / "segments_manifest.json").write_text(
        json.dumps({"source_video": {"id": "test-source"},
                    "segments": [{"id": "segment_01", "source_start_sec": 4.0,
                                  "source_end_sec": 64.0,
                                  "output": {"path": "segment_01.mp4"}}]})
    )  # fmt: skip
    ground_truth = annotations / "ground_truth.json"
    ground_truth.write_text(
        json.dumps({
            "schema_version": "1.0", "selection_mode": "short_video_pilot",
            "source_video": source, "segments": [segment],
            "annotations": [{
                "event_id": "event_0001", "segment_id": "segment_01",
                "label": "made", "shot_release_sec": 9.0, "rim_crossing_sec": 10.0,
                "anchor_sec": 10.0, "annotator": "user", "notes": "",
                "reviewed": True, "observability": "evaluable"}],
            "segment_reviews": [],
        })
    )  # fmt: skip
    (annotations / "roster.json").write_text(
        json.dumps({"source_video": source, "teams": [
            {"team_id": "team_a", "name": "Squadra A", "jersey_colors": "bianca"},
            {"team_id": "team_b", "name": "Squadra B", "jersey_colors": "blu"}]})
    )  # fmt: skip
    (annotations / "shooter_drafts.json").write_text(
        json.dumps({"source_video": source, "annotator": "claude", "method": "visual",
                    "drafts": [{"event_id": "event_0001", "team_id": "team_b",
                                "jersey_number": "4", "evidence_times_sec": [9.5],
                                "notes": "Blu #4"}]})
    )  # fmt: skip
    for name, value in {
        "VIDEO_REPORT": report, "FRAMES_DIR": tmp_path / "frames",
        "SEGMENTS_PATH": annotations / "segments.json",
        "EXTRACTED_SEGMENTS_DIR": extracted, "GROUND_TRUTH_PATH": ground_truth,
        "ROSTER_PATH": annotations / "roster.json",
        "SHOOTER_DRAFTS_PATH": annotations / "shooter_drafts.json",
    }.items():  # fmt: skip
        monkeypatch.setenv(f"BASKETVISION_{name}", str(value))

    app_path = Path(__file__).parents[2] / "apps" / "annotation_app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    app.selectbox(key="gt_selected_event").select("event_0001")
    app.run()
    assert any("Bozza di Claude" in item.value for item in app.info)
    shooter_team = next(s for s in app.selectbox if s.label == "Squadra del tiratore")
    assert shooter_team.value == "team_b"

    def save() -> None:
        next(b for b in app.button if b.label == "Salva annotazione").click()
        app.run()

    # Without the review tick the draft is not saved and the file stays 1.0.
    save()
    saved = json.loads(ground_truth.read_text())
    assert saved["schema_version"] == "1.0" and "shooter_team_id" not in str(saved)

    next(c for c in app.checkbox if c.label.startswith("Tiratore revisionato")).check()
    save()
    saved = json.loads(ground_truth.read_text())
    assert saved["schema_version"] == "1.1"
    (annotation,) = saved["annotations"]
    assert annotation["shooter_reviewed"] is True
    assert (annotation["shooter_team_id"], annotation["shooter_jersey_number"]) == (
        "team_b",
        "4",
    )
    assert (annotation["anchor_sec"], annotation["shot_release_sec"]) == (10.0, 9.0)
