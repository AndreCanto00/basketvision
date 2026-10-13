from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from basketvision.annotation.schema import SegmentManifest
from basketvision.cli import main
from basketvision.models.base import DetectorAdapter, ModelMetadata, RawDetection
from basketvision.tracking.segment_detect import detect_segment
from basketvision.video.metadata import inspect_video

WIDTH, HEIGHT, FPS, FRAMES = 320, 240, 10, 620  # 62 s: segments need >= 60 s
SEGMENT_FRAMES = 611  # 0.0-61.0 s inclusive
BALL = 12
STATIC_BOX = (40.0, 200.0, 56.0, 214.0)  # a "bench object" the fake model sees


def _ball_x(index: int) -> int:
    # Bounces between x 20 and 290 at 30 px/frame (300 px/s).
    period = 2 * 270
    position = (30 * index) % period
    return 20 + (position if position <= 270 else period - position)


def _hidden(index: int) -> bool:
    return index % 50 in (25, 26)  # two missing frames every 5 s


class BrightSquareDetector(DetectorAdapter):
    """Fake model: the white square is a ball, plus one fixed false positive."""

    def _predict_raw(self, frame: np.ndarray) -> list[RawDetection]:
        found: list[RawDetection] = [
            RawDetection(
                class_id=37, class_name="sports ball", confidence=0.35,
                x1=STATIC_BOX[0], y1=STATIC_BOX[1], x2=STATIC_BOX[2], y2=STATIC_BOX[3],
            )
        ]  # fmt: skip
        ys, xs = np.nonzero(frame.min(axis=2) > 240)
        if len(xs) > 20:
            found.append(
                RawDetection(
                    class_id=37, class_name="sports ball", confidence=0.8,
                    x1=float(xs.min()), y1=float(ys.min()),
                    x2=float(xs.max() + 1), y2=float(ys.max() + 1),
                )
            )  # fmt: skip
        return found


def _metadata() -> ModelMetadata:
    return ModelMetadata(
        model_key="fake",
        adapter="fake",
        variant="Fake",
        revision="1",
        package=None,
        weights_filename="fake.pth",
        weights_sha256="0" * 64,
        device="cpu",
        min_detection_confidence=0.3,
        classes=("sports ball", "person"),
    )


@pytest.fixture
def project(tmp_path: Path) -> dict[str, Path]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required")
    rng = np.random.default_rng(5)
    coarse = rng.integers(0, 200, size=(HEIGHT // 4, WIDTH // 4), dtype=np.uint8)
    background = cv2.resize(coarse, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    background = np.repeat(np.minimum(background, 200)[:, :, None], 3, axis=2)
    frames = []
    for index in range(FRAMES):
        frame = background.copy()
        if not _hidden(index):
            x = _ball_x(index)
            frame[100 : 100 + BALL, x : x + BALL] = 255
        frames.append(frame.tobytes())
    video = tmp_path / "game.mp4"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
            "-i", "pipe:0", "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p",
            str(video),
        ],
        input=b"".join(frames),
        check=True,
        capture_output=True,
        timeout=120,
    )  # fmt: skip
    report = inspect_video(video)
    segments = tmp_path / "segments.json"
    segments.write_text(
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
                        "start_sec": 0.0,
                        "end_sec": 61.0,
                        "difficulty": "easy",
                    }
                ],
            }
        ).model_dump_json()
    )
    config = tmp_path / "ball_tracking.yaml"
    # The fake detector speaks COCO class names, like the COCO configuration.
    repository_config = Path("configs/ball_tracking_coco.yaml").read_text()
    config.write_text(
        repository_config.replace(
            "content_roi: {x1: 115, y1: 109, x2: 2089, y2: 1220}",
            f"content_roi: {{x1: 0, y1: 0, x2: {WIDTH}, y2: {HEIGHT}}}",
        ).replace("overlay_video_width_px: 1280", "overlay_video_width_px: 160")
    )
    return {"video": video, "segments": segments, "config": config}


def test_detect_then_track_segment(project: dict[str, Path], tmp_path: Path) -> None:
    from basketvision.models.base import Roi

    detections = detect_segment(
        BrightSquareDetector(_metadata()),
        project["video"],
        project["segments"],
        "segment_01",
        tmp_path / "detect",
        content_roi=Roi(x1=0, y1=0, x2=WIDTH, y2=HEIGHT),
        camera_downscale=2,
    )
    payload = json.loads(detections.read_text())
    assert len(payload["frames"]) == SEGMENT_FRAMES
    assert payload["frames"][0]["camera_shift_px"] is None
    shifts = [f["camera_shift_px"] for f in payload["frames"][1:]]
    assert max(abs(v) for shift in shifts for v in shift) < 1.0  # still camera
    with pytest.raises(Exception, match="refusing to overwrite"):
        detect_segment(
            BrightSquareDetector(_metadata()),
            project["video"],
            project["segments"],
            "segment_01",
            tmp_path / "detect",
            content_roi=Roi(x1=0, y1=0, x2=WIDTH, y2=HEIGHT),
            camera_downscale=2,
        )

    out = tmp_path / "track"
    argv = [
        "ball", "track", "--detections", str(detections),
        "--config", str(project["config"]), "--ground-truth", str(tmp_path / "none"),
        "--out", str(out),
    ]  # fmt: skip
    assert main(argv) == 0

    result = json.loads((out / "ball_tracks.json").read_text())
    classes = {t["class"] for t in result["tracks"]}
    assert classes == {"ball", "static"}
    static = [t for t in result["tracks"] if t["class"] == "static"]
    assert len(static) == 1 and static[0]["observations"] == SEGMENT_FRAMES
    statuses = [f["status"] for f in result["frames"]]
    hidden = [i for i in range(SEGMENT_FRAMES) if _hidden(i)]
    assert all(statuses[i] == "interpolated" for i in hidden)
    assert statuses.count("observed") == SEGMENT_FRAMES - len(hidden)
    assert all(f["competing_tracks"] == 0 for f in result["frames"])
    for index in (10, 100, 333):
        box = result["frames"][index]["box"]
        assert abs(box[0] - _ball_x(index)) <= 2
    assert result["summary"]["shot_windows"] == []
    assert (out / "report.md").read_text().startswith("# Ball tracking")
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames", "-of", "json",
            str(out / "ball_tracks.mp4"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )  # fmt: skip
    stream = json.loads(probe.stdout)["streams"][0]
    assert int(stream["nb_read_frames"]) == SEGMENT_FRAMES
    assert main(argv) == 2  # refuses to overwrite
