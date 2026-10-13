from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

APP = Path(__file__).parents[2] / "apps" / "team_crops_app.py"
SOURCE = {"id": "test-source", "path": "video.mp4", "duration_sec": 100.0}


def _setup(tmp_path: Path, monkeypatch) -> Path:
    report = tmp_path / "video_report.json"
    report.write_text(json.dumps({"source_video": SOURCE}))
    roster = tmp_path / "roster.json"
    roster.write_text(
        json.dumps(
            {
                "source_video": SOURCE,
                "teams": [
                    {
                        "team_id": "team_a",
                        "name": "Squadra A",
                        "jersey_colors": "bianca",
                    },
                    {"team_id": "team_b", "name": "Squadra B", "jersey_colors": "blu"},
                ],
            }
        )
    )
    (tmp_path / "labels").mkdir()
    crops = []
    for index, draft in ((1, "team_a"), (2, None)):
        Image.new("RGB", (20, 40), (200, 200, 200)).save(
            tmp_path / "labels" / f"crop_{index:04d}.jpg"
        )
        crops.append(
            {
                "crop_id": f"crop_{index:04d}",
                "image": f"labels/crop_{index:04d}.jpg",
                "decode_index": index,
                "source_time_sec": float(index),
                "sample_set": "whole_video_1fps",
                "box_xyxy": [0, 0, 20, 40],
                "detector_class": "player",
                "detection_confidence": 0.9,
                "draft_label": draft,
                "draft_annotator": None if draft is None else "claude",
            }
        )
    labels = tmp_path / "labels.json"
    labels.write_text(
        json.dumps(
            {
                "source_video": SOURCE,
                "sampling": {
                    "probe_path": "p.json", "probe_sha256": "a" * 64, "method": "m",
                    "classes": ["player"], "min_confidence": 0.3,
                    "per_set": {"whole_video_1fps": 2}, "margin": 0.05,
                },
                "crops": crops,
            }
        )
    )  # fmt: skip
    monkeypatch.setenv("BASKETVISION_VIDEO_REPORT", str(report))
    monkeypatch.setenv("BASKETVISION_ROSTER_PATH", str(roster))
    monkeypatch.setenv("BASKETVISION_TEAM_CROPS_PATH", str(labels))
    return labels


def test_crop_review_saves_human_labels_and_completion(
    tmp_path: Path, monkeypatch
) -> None:
    labels = _setup(tmp_path, monkeypatch)
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception and not app.error
    assert [s.value for s in app.selectbox] == ["team_a", "team_a"]
    assert "bozza" in app.selectbox[0].label and "bozza" not in app.selectbox[1].label

    app.selectbox[1].select("referee")
    next(b for b in app.button if "pagina" in b.label).click()
    app.run()
    saved = json.loads(labels.read_text())
    first, second = saved["crops"]
    assert (first["draft_label"], first["label"], first["reviewed"]) == (
        "team_a",
        "team_a",
        True,
    )
    assert (second["draft_label"], second["label"]) == (None, "referee")
    assert any("Tutti i crop sono revisionati" in s.value for s in app.success)

    app.checkbox[0].check()
    next(b for b in app.button if b.label == "Salva stato revisione").click()
    app.run()
    assert json.loads(labels.read_text())["review"]["completed"] is True
    assert app.metric[2].value == "sì"
