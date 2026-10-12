from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from basketvision.annotation.hoop import HoopRoiManifest, HoopRoiStorageError
from basketvision.annotation.hoop_render import render_hoop_check
from basketvision.annotation.schema import SegmentManifest
from basketvision.video.metadata import inspect_video

APP = Path(__file__).parents[2] / "apps" / "hoop_roi_app.py"


@pytest.fixture
def project(tmp_path: Path, monkeypatch) -> dict[str, Path]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required")
    video = tmp_path / "game.mp4"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi",
            "-i", "testsrc2=size=320x240:rate=5:duration=70",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )  # fmt: skip
    report = inspect_video(video)
    report_path = tmp_path / "video_report.json"
    report_path.write_text(json.dumps(report))
    segments_path = tmp_path / "segments.json"
    segments_path.write_text(
        SegmentManifest.model_validate(
            {
                "selection_mode": "short_video_pilot",
                "source_video": {
                    "id": report["source_video"]["id"],
                    "path": report["source_video"]["path"],
                    "duration_sec": report["source_video"]["duration_sec"],
                },
                "segments": [
                    {
                        "id": "segment_01",
                        "start_sec": 2.0,
                        "end_sec": 64.0,
                        "difficulty": "easy",
                    }
                ],
            }
        ).model_dump_json()
    )
    rois_path = tmp_path / "annotations" / "hoop_rois.json"
    monkeypatch.setenv("BASKETVISION_VIDEO_REPORT", str(report_path))
    monkeypatch.setenv("BASKETVISION_SEGMENTS_PATH", str(segments_path))
    monkeypatch.setenv("BASKETVISION_HOOP_ROIS_PATH", str(rois_path))
    return {"video": video, "segments": segments_path, "rois": rois_path}


def test_hoop_app_saves_visible_roi_and_rejects_overlap(
    project: dict[str, Path],
) -> None:
    app = AppTest.from_file(str(APP), default_timeout=30).run()

    assert not app.exception
    assert app.title[0].value == "BasketVision — ROI del canestro per scena"
    assert app.metric[3].value == "62.0 s"  # whole segment unknown at start

    for widget, value in zip(app.number_input[:4], (200, 40, 260, 90), strict=True):
        widget.set_value(value)
    app.radio[1].set_value("left")
    app.number_input[5].set_value(30.0)
    app.button[0].click().run()

    assert not app.exception
    saved = json.loads(project["rois"].read_text())
    entry = saved["entries"][0]
    assert entry["id"] == "hoop_0001"
    assert entry["box"] == {"x1": 200, "y1": 40, "x2": 260, "y2": 90}
    assert entry["side"] == "left"
    assert (entry["valid_from_sec"], entry["valid_to_sec"]) == (2.0, 30.0)
    assert app.metric[1].value == "28.0 s"
    assert app.metric[3].value == "34.0 s"

    element = next(
        box for box in app.selectbox if box.label == "Elemento da creare o modificare"
    )
    assert element.value == "hoop_0001"  # the active interval is preselected
    element.select("Nuovo").run()
    app.button[0].click().run()

    assert any("overlap" in error.value for error in app.error)
    assert len(json.loads(project["rois"].read_text())["entries"]) == 1


def test_hoop_app_saves_not_visible_interval(project: dict[str, Path]) -> None:
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.slider[0].set_value(40.0).run()
    app.radio[0].set_value("not_visible").run()

    assert len(app.number_input) == 2  # no box fields when not visible
    app.text_area[0].set_value("camera on the crowd")
    app.button[0].click().run()

    entry = json.loads(project["rois"].read_text())["entries"][0]
    assert entry["status"] == "not_visible"
    assert entry["box"] is None and entry["side"] is None
    assert (entry["keyframe_sec"], entry["valid_to_sec"]) == (40.0, 64.0)


def test_render_hoop_check_writes_every_segment_frame(
    project: dict[str, Path], tmp_path: Path
) -> None:
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.number_input[5].set_value(20.0)
    app.button[0].click().run()
    rois = HoopRoiManifest.model_validate_json(project["rois"].read_text())
    selection = SegmentManifest.model_validate_json(project["segments"].read_text())
    output = tmp_path / "check" / "segment_01.mp4"

    render_hoop_check(rois, selection, "segment_01", output, width_px=160)

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames,width,height", "-of", "json",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )  # fmt: skip
    stream = json.loads(probe.stdout)["streams"][0]
    assert (stream["width"], stream["height"]) == (160, 120)
    assert int(stream["nb_read_frames"]) == 311  # 2.0-64.0 s at 5 fps
    assert not list(output.parent.glob(".*.mp4"))
    with pytest.raises(HoopRoiStorageError, match="refusing to overwrite"):
        render_hoop_check(rois, selection, "segment_01", output)
