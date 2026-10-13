from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from basketvision.annotation.hoop import HoopRoiManifest, save_hoop_rois_atomic
from basketvision.annotation.schema import SegmentManifest, SourceVideo
from basketvision.cli import main
from basketvision.video.metadata import inspect_video

WIDTH, HEIGHT, FPS, FRAMES = 320, 240, 2, 124  # 62 s: segments need >= 60 s
SEGMENT_FRAMES = 123  # 0.0-61.0 s inclusive
HOOP = (300, 60, 330, 90)  # world coordinates of the "rim"


def _world() -> np.ndarray:
    rng = np.random.default_rng(3)
    coarse = rng.integers(0, 256, size=(HEIGHT // 4, 900 // 4), dtype=np.uint8)
    return cv2.resize(coarse, (900, HEIGHT), interpolation=cv2.INTER_CUBIC)


def _camera(index: int) -> int:
    # Still for 2 s, pan right 5 px/frame for 10 s, then still.
    return 100 + 5 * min(max(index - 4, 0), 20)


@pytest.fixture
def project(tmp_path: Path) -> dict[str, Path]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required")
    world = _world()
    raw = b"".join(
        np.repeat(world[:, _camera(i) : _camera(i) + WIDTH, None], 3, axis=2).tobytes()
        for i in range(FRAMES)
    )
    video = tmp_path / "game.mp4"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
            "-i", "pipe:0", "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p",
            str(video),
        ],
        input=raw,
        check=True,
        capture_output=True,
        timeout=60,
    )  # fmt: skip
    report = inspect_video(video)
    source = SourceVideo(
        id=report["source_video"]["id"],
        path=report["source_video"]["path"],
        duration_sec=report["source_video"]["duration_sec"],
    )
    segments = tmp_path / "segments.json"
    segments.write_text(
        SegmentManifest.model_validate(
            {
                "selection_mode": "short_video_pilot",
                "source_video": source.model_dump(),
                "segments": [
                    {
                        "id": "segment_01",
                        "start_sec": 0.0,
                        "end_sec": 61.0,
                        "difficulty": "easy",
                    }
                ],
            }
        ).model_dump_json()
    )
    x1, y1, x2, y2 = HOOP
    rois = tmp_path / "hoop_rois.json"
    save_hoop_rois_atomic(
        HoopRoiManifest.model_validate(
            {
                "source_video": source.model_dump(),
                "frame_width_px": WIDTH,
                "frame_height_px": HEIGHT,
                "entries": [
                    {
                        "id": "hoop_0001",
                        "keyframe_sec": 1.0,
                        "valid_from_sec": 0.0,
                        "valid_to_sec": 2.0,
                        "status": "visible",
                        "side": "right",
                        "box": {"x1": x1 - 100, "y1": y1, "x2": x2 - 100, "y2": y2},
                        "annotator": "tester",
                    }
                ],
            }
        ),
        rois,
    )
    config = tmp_path / "hoop_tracking.yaml"
    config.write_text(
        "\n".join(
            [
                'schema_version: "1.0"',
                f"content_roi: {{x1: 0, y1: 0, x2: {WIDTH}, y2: {HEIGHT}}}",
                "downscale: 1",
                "context_margin_px: 12",
                "search_radius_px: 24",
                "max_step_px: 24",
                "min_score: 0.6",
                "min_anchor_score: 0.5",
                "template_update_min_score: 0.9",
                "template_update_rate: 0.1",
                "max_failed_frames: 3",
                "reacquire: true",
                "reacquire_min_score: 0.85",
                "conflict_px: 8",
                "overlay_video_width_px: 160",
            ]
        )
    )
    return {"segments": segments, "rois": rois, "config": config}


def test_hoop_track_cli_writes_records_report_and_video(
    project: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "runs" / "track"
    argv = [
        "hoop", "track", "--rois", str(project["rois"]),
        "--segments", str(project["segments"]), "--segment", "segment_01",
        "--config", str(project["config"]), "--out", str(out),
    ]  # fmt: skip

    assert main(argv) == 0

    payload = json.loads((out / "hoop_track.json").read_text())
    frames = payload["frames"]
    assert len(frames) == SEGMENT_FRAMES
    assert [f["status"] for f in frames].count("annotated") == 1
    assert all(f["status"] in {"annotated", "propagated"} for f in frames)
    for index, frame in enumerate(frames):
        # The box follows the pan to within a pixel of the true position.
        assert abs(frame["box"]["x1"] - (HOOP[0] - _camera(index))) <= 1
    summary = payload["summary"]
    assert summary["manual_coverage_seconds"]["unknown"] == pytest.approx(59.0)
    assert summary["unknown_frames_by_reason"] == {}
    assert payload["leave_one_out"]["keyframes"] == 1
    assert payload["inputs"]["hoop_rois_sha256"]
    assert (out / "report.md").read_text().startswith("# Hoop propagation")
    assert (out / "timeline.png").stat().st_size > 0
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames", "-of", "json",
            str(out / "hoop_track.mp4"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )  # fmt: skip
    stream = json.loads(probe.stdout)["streams"][0]
    assert int(stream["nb_read_frames"]) == SEGMENT_FRAMES
    assert not list(out.parent.glob(".track-*"))

    assert main(argv) == 2  # refuses to overwrite


def test_hoop_track_without_video(project: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "track"
    argv = [
        "hoop", "track", "--rois", str(project["rois"]),
        "--segments", str(project["segments"]), "--segment", "segment_01",
        "--config", str(project["config"]), "--out", str(out), "--no-video",
    ]  # fmt: skip

    assert main(argv) == 0
    assert sorted(p.name for p in out.iterdir()) == [
        "hoop_track.json",
        "report.md",
        "timeline.png",
    ]
