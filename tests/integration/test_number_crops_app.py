from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

APP = Path(__file__).parents[2] / "apps" / "number_crops_app.py"
SOURCE = {"id": "test-source", "path": "video.mp4", "duration_sec": 100.0}


def _setup(tmp_path: Path, monkeypatch) -> Path:
    report = tmp_path / "video_report.json"
    report.write_text(json.dumps({"source_video": SOURCE}))
    (tmp_path / "labels").mkdir()
    crops = []
    for index, draft in ((1, "22"), (2, "illegible"), (3, None)):
        Image.new("RGB", (20, 30), (200, 200, 200)).save(
            tmp_path / "labels" / f"num_{index:04d}.jpg"
        )
        crops.append(
            {
                "crop_id": f"num_{index:04d}",
                "image": f"labels/num_{index:04d}.jpg",
                "decode_index": index,
                "source_time_sec": float(index),
                "sample_set": "shot_windows",
                "box_xyxy": [0, 0, 20, 30],
                "detection_confidence": 0.8,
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
                    "classes": ["number"], "min_confidence": 0.3,
                    "per_set": {"shot_windows": 3}, "margin": 0.3,
                },
                "crops": crops,
            }
        )
    )  # fmt: skip
    monkeypatch.setenv("BASKETVISION_VIDEO_REPORT", str(report))
    monkeypatch.setenv("BASKETVISION_NUMBER_CROPS_PATH", str(labels))
    return labels


def test_number_review_saves_labels_and_rejects_bad_input(
    tmp_path: Path, monkeypatch
) -> None:
    labels = _setup(tmp_path, monkeypatch)
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception and not app.error
    inputs = [t for t in app.text_input if t.label.startswith("num_")]
    assert [t.value for t in inputs] == ["22", "?", ""]
    assert "bozza" in inputs[0].label and "bozza" not in inputs[2].label

    save = next(b for b in app.button if "pagina" in b.label)
    inputs[2].input("123")
    save.click()
    app.run()
    assert app.error and "cifre" in app.error[0].value
    assert all(not c.get("reviewed") for c in json.loads(labels.read_text())["crops"])

    next(t for t in app.text_input if t.label.startswith("num_0003")).input("x")
    next(b for b in app.button if "pagina" in b.label).click()
    app.run()
    crops = json.loads(labels.read_text())["crops"]
    saved = [(c["label"], c["reviewed"]) for c in crops]
    assert saved == [("22", True), ("illegible", True), ("not_number", True)]
    assert any("Tutti i crop sono revisionati" in s.value for s in app.success)
