from __future__ import annotations

import hashlib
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
from basketvision.models.base import DetectorAdapter, RawDetection
from basketvision.models.registry import register_adapter, unregister_adapter
from basketvision.video.metadata import inspect_video

WIDTH, HEIGHT, FPS, FRAMES = 320, 240, 5, 310  # 62 s: segments need >= 60 s
HOOP = (250, 60, 280, 90)
BALL = 10
WEIGHTS = b"fake-pipeline-weights"
REPO_CONFIGS = Path(__file__).resolve().parents[2] / "configs"
STAGES = [
    "01_hoop_track", "02_ball_detect", "03_ball_track", "04_candidates",
    "05_shots", "06_events", "08_clips", "09_montage", "10_debug",
]  # fmt: skip


def _ball_x(index: int) -> int:
    return 20 + (index * 50) % 250  # 250 px/s, below the rim: no shot


class WhiteSquareDetector(DetectorAdapter):
    def _predict_raw(self, frame: np.ndarray) -> list[RawDetection]:
        ys, xs = np.nonzero(frame.min(axis=2) > 240)
        if len(xs) < 20:
            return []
        return [
            RawDetection(
                class_id=0, class_name="ball", confidence=0.8,
                x1=float(xs.min()), y1=float(ys.min()),
                x2=float(xs.max() + 1), y2=float(ys.max() + 1),
            )
        ]  # fmt: skip


@pytest.fixture
def project(tmp_path: Path):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required")
    rng = np.random.default_rng(7)
    coarse = rng.integers(0, 200, size=(HEIGHT // 4, WIDTH // 4), dtype=np.uint8)
    world = cv2.resize(coarse, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    world = np.repeat(np.minimum(world, 200)[:, :, None], 3, axis=2)
    frames = []
    for index in range(FRAMES):
        frame = world.copy()
        x = _ball_x(index)
        frame[150 : 150 + BALL, x : x + BALL] = 255
        frames.append(frame.tobytes())
    video = tmp_path / "game.mp4"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
            "-i", "pipe:0", "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p",
            str(video),
        ],
        input=b"".join(frames), check=True, capture_output=True, timeout=120,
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
                    {"id": "segment_01", "start_sec": 0.0, "end_sec": 61.0,
                     "difficulty": "easy"}
                ],
            }
        ).model_dump_json()
    )  # fmt: skip
    rois = tmp_path / "hoop_rois.json"
    x1, y1, x2, y2 = HOOP
    save_hoop_rois_atomic(
        HoopRoiManifest.model_validate(
            {
                "source_video": source.model_dump(),
                "frame_width_px": WIDTH,
                "frame_height_px": HEIGHT,
                "entries": [
                    {"id": "hoop_0001", "keyframe_sec": 1.0, "valid_from_sec": 0.0,
                     "valid_to_sec": 2.0, "status": "visible", "side": "right",
                     "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                     "annotator": "tester"}
                ],
            }
        ),
        rois,
    )  # fmt: skip

    # Repository configurations, adapted to the small synthetic picture and a
    # fake detector registered in-process.
    configs = tmp_path / "configs"
    shutil.copytree(REPO_CONFIGS, configs)
    roi = f"content_roi: {{x1: 0, y1: 0, x2: {WIDTH}, y2: {HEIGHT}}}"
    for name in ("hoop_tracking.yaml", "ball_tracking.yaml"):
        path = configs / name
        text = path.read_text().replace(
            "content_roi: {x1: 115, y1: 109, x2: 2089, y2: 1220}", roi
        )
        path.write_text(text.replace("overlay_video_width_px: 1280",
                                     "overlay_video_width_px: 160"))  # fmt: skip
    cache = tmp_path / "cache"
    (cache / "fake" / "1").mkdir(parents=True)
    (cache / "fake" / "1" / "fake.pth").write_bytes(WEIGHTS)
    (configs / "models.yaml").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "active_detector": "fake",
                "cache_dir": str(cache),
                "models": {
                    "fake": {
                        "adapter": "fake_pipeline", "variant": "Fake", "revision": "1",
                        "approved": True,
                        "approval": {"decision": "D999", "date": "2026-10-13"},
                        "license": {"code": "MIT", "weights": "MIT",
                                    "commercial_use": "permitted"},
                        "weights": {
                            "filename": "fake.pth",
                            "url": "https://example.invalid/fake.pth",
                            "sha256": hashlib.sha256(WEIGHTS).hexdigest(),
                        },
                        "inference": {"device_priority": ["cpu"],
                                      "min_detection_confidence": 0.3,
                                      "classes": ["ball"]},
                    }
                },
            }
        )
    )  # fmt: skip
    ball_config = configs / "ball_tracking.yaml"
    ball_config.write_text(
        ball_config.read_text()
        .replace("models_config: configs/models.yaml",
                 f"models_config: {configs / 'models.yaml'}")
        .replace("model: basketball_rfdetr_v13", "model: fake")
    )  # fmt: skip
    register_adapter(
        "fake_pipeline", lambda path, metadata, entry: WhiteSquareDetector(metadata)
    )
    yield {
        "video": video, "segments": segments, "rois": rois, "configs": configs,
    }  # fmt: skip
    unregister_adapter("fake_pipeline")


def test_run_chains_every_stage_and_resumes(project, tmp_path: Path) -> None:
    out = tmp_path / "run"
    argv = [
        "run", "--input", str(project["video"]), "--segments", str(project["segments"]),
        "--rois", str(project["rois"]), "--no-ground-truth",
        "--config-dir", str(project["configs"]),
        "--ball-config", str(project["configs"] / "ball_tracking.yaml"),
        "--device", "cpu", "--out", str(out),
    ]  # fmt: skip
    assert main(argv) == 0

    summary = json.loads((out / "pipeline.json").read_text())
    assert [s["stage"] for s in summary["stages"]] == STAGES
    assert {s["status"] for s in summary["stages"]} == {"ran"}
    assert not (out / "07_evaluation").exists()  # no ground truth
    events = json.loads((out / "06_events" / "events.json").read_text())
    assert events["events"] == []  # the ball never goes above the rim
    ball = json.loads((out / "03_ball_track" / "ball_tracks.json").read_text())
    assert ball["inputs"]["model"]["model_key"] == "fake"
    observed = sum(f["status"] == "observed" for f in ball["frames"])
    assert observed > 0.9 * len(ball["frames"])

    # Interrupted montage: its directory lacks the result file. Rerunning reuses
    # every completed stage and recomputes only the montage.
    (out / "09_montage" / "montage_manifest.json").unlink()
    assert main(argv) == 0
    summary = json.loads((out / "pipeline.json").read_text())
    statuses = {s["stage"]: s["status"] for s in summary["stages"]}
    assert statuses.pop("09_montage") == "ran"
    assert set(statuses.values()) == {"reused"}
    assert len(list(out.glob("09_montage.failed-*"))) == 1
    assert (out / "09_montage" / "montage_manifest.json").is_file()


def test_run_refuses_missing_inputs(project, tmp_path: Path) -> None:
    argv = [
        "run", "--input", str(tmp_path / "absent.mp4"),
        "--segments", str(project["segments"]), "--rois", str(project["rois"]),
        "--out", str(tmp_path / "run"),
    ]  # fmt: skip
    assert main(argv) == 2
    assert not (tmp_path / "run").exists()
