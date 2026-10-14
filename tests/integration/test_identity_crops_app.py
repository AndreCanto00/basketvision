from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

APP = Path(__file__).parents[2] / "apps" / "identity_crops_app.py"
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
                    {"team_id": "team_a", "name": "Squadra A", "jersey_colors": "b"},
                    {"team_id": "team_b", "name": "Squadra B", "jersey_colors": "n"},
                ],
            }
        )
    )
    (tmp_path / "labels").mkdir()
    crops = []
    for index, draft in ((1, "team_a#6"), (2, "team_b#?"), (3, "referee"), (4, None)):
        Image.new("RGB", (20, 40), (200, 200, 200)).save(
            tmp_path / "labels" / f"idc_{index:04d}.jpg"
        )
        crops.append(
            {
                "crop_id": f"idc_{index:04d}",
                "image": f"labels/idc_{index:04d}.jpg",
                "decode_index": index,
                "source_time_sec": 30.0 + index,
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
                    "classes": ["player"], "min_confidence": 0.5,
                    "per_set": {"all_frames": 4}, "margin": 0.1,
                },
                "crops": crops,
            }
        )
    )  # fmt: skip
    monkeypatch.setenv("BASKETVISION_VIDEO_REPORT", str(report))
    monkeypatch.setenv("BASKETVISION_ROSTER_PATH", str(roster))
    monkeypatch.setenv("BASKETVISION_IDENTITY_CROPS_PATH", str(labels))
    return labels


def test_identity_review_saves_labels_and_rejects_bad_input(
    tmp_path: Path, monkeypatch
) -> None:
    labels = _setup(tmp_path, monkeypatch)
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception and not app.error
    inputs = [t for t in app.text_input if t.label.startswith("idc_")]
    assert [t.value for t in inputs] == ["a6", "b?", "r", ""]

    inputs[3].input("c5")  # no team "c"
    next(b for b in app.button if "pagina" in b.label).click()
    app.run()
    assert app.error and "squadra" in app.error[0].value

    next(t for t in app.text_input if t.label.startswith("idc_0004")).input("B00")
    next(b for b in app.button if "pagina" in b.label).click()
    app.run()
    crops = json.loads(labels.read_text())["crops"]
    assert [c["label"] for c in crops] == [
        "team_a#6",
        "team_b#?",
        "referee",
        "team_b#00",
    ]
    assert all(c["reviewed"] for c in crops)
