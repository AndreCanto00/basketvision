from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

from basketvision.cli import main
from basketvision.config import load_models_config
from basketvision.models.base import DetectorAdapter, ModelMetadata, RawDetection
from basketvision.models.cache import fetch_weights
from basketvision.models.registry import register_adapter, unregister_adapter
from basketvision.video.decode import iter_frames
from basketvision.video.metadata import inspect_video
from basketvision.video.sampling import read_frame_timeline

WEIGHTS = b"w" * 64


class StaticBallAdapter(DetectorAdapter):
    """Reports a fixed 'ball' (a static false positive) plus a moving one."""

    calls = 0

    def _predict_raw(self, frame: np.ndarray) -> list[RawDetection]:
        self.calls += 1
        moving_x = float((self.calls * 7) % (frame.shape[1] - 20))
        return [
            RawDetection(
                class_id=37, class_name="sports ball", confidence=0.4,
                x1=10, y1=10, x2=20, y2=20,
            ),
            RawDetection(
                class_id=37, class_name="sports ball", confidence=0.9,
                x1=moving_x, y1=30, x2=moving_x + 10, y2=40,
            ),
        ]  # fmt: skip


@pytest.fixture
def synthetic_video(tmp_path: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required")
    destination = tmp_path / "game.mp4"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi",
            "-i", "testsrc2=size=128x96:rate=20:duration=5",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(destination),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )  # fmt: skip
    return destination


def test_iter_frames_streams_exact_selected_frames(synthetic_video: Path) -> None:
    _, _, points = read_frame_timeline(synthetic_video, ffprobe_executable="ffprobe")
    chosen = [*points[3:9], points[40]]

    decoded = list(iter_frames(synthetic_video, chosen, width_px=128, height_px=96))

    assert [p.decode_index for p, _ in decoded] == [3, 4, 5, 6, 7, 8, 40]
    assert all(f.shape == (96, 128, 3) and f.dtype == np.uint8 for _, f in decoded)
    assert not np.array_equal(decoded[0][1], decoded[-1][1])


def test_benchmark_end_to_end_with_fake_detector(
    synthetic_video: Path, tmp_path: Path
) -> None:
    source_id = inspect_video(synthetic_video)["source_video"]["id"]
    models_path = tmp_path / "models.yaml"
    models_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "active_detector": "fake",
                "cache_dir": str(tmp_path / "cache"),
                "models": {
                    "fake": {
                        "adapter": "static-ball",
                        "variant": "Fake",
                        "revision": "1",
                        "approved": True,
                        "approval": {"decision": "D999", "date": "2026-10-12"},
                        "license": {
                            "code": "MIT",
                            "weights": "MIT",
                            "commercial_use": "permitted",
                        },
                        "weights": {
                            "filename": "fake.bin",
                            "url": "https://example.invalid/fake.bin",
                            "sha256": hashlib.sha256(WEIGHTS).hexdigest(),
                        },
                        "inference": {
                            "device_priority": ["cpu"],
                            "min_detection_confidence": 0.15,
                            "classes": ["sports ball"],
                        },
                    }
                },
            }
        )
    )
    models = load_models_config(models_path)
    key, entry = models.entry()
    fetch_weights(
        models.cache_dir,
        key,
        entry,
        accept_license=True,
        opener=lambda url: io.BytesIO(WEIGHTS),
    )
    ground_truth = tmp_path / "ground_truth.json"
    ground_truth.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "selection_mode": "short_video_pilot",
                "source_video": {
                    "id": source_id,
                    "path": str(synthetic_video),
                    "duration_sec": 5.0,
                },
                "segments": [
                    {"id": "segment_01", "start_sec": 1.0, "end_sec": 4.0,
                     "difficulty": "easy", "notes": ""}
                ],
                "annotations": [
                    {"event_id": "event_0001", "segment_id": "segment_01",
                     "label": "made", "shot_release_sec": 2.0,
                     "rim_crossing_sec": 3.0, "anchor_sec": 3.0,
                     "annotator": "test", "notes": "", "reviewed": True}
                ],
                "segment_reviews": [],
            }
        )
    )  # fmt: skip
    config_path = tmp_path / "benchmark.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "source_video": str(synthetic_video),
                "ground_truth": str(ground_truth),
                "models_config": str(models_path),
                "content_roi": {"x1": 4, "y1": 4, "x2": 124, "y2": 92},
                "coverage_every_sec": 0.5,
                "dense_segment_id": "segment_01",
                "cpu_latency_frames": 3,
                "overlay_video_width_px": 64,
                "analysis": {
                    "ball_class": "sports ball",
                    "confidence_bands": [0.15, 0.5],
                    "multi_ball_min_confidence": 0.3,
                    "window_min_confidence": 0.3,
                    "sampling_rates_fps": [10],
                    "shot_window_pre_release_sec": 0.5,
                    "shot_window_post_anchor_sec": 0.5,
                    "static_min_iou": 0.5,
                    "static_max_gap_sec": 1.5,
                    "static_min_duration_sec": 2.0,
                    "static_max_center_shift_px": 20,
                    "static_min_fill_ratio": 0.5,
                },
                "variants": [
                    {"name": "full", "roi": None},
                    {"name": "crop", "roi": "content"},
                ],
            }
        )
    )

    def factory(path: Path, metadata: ModelMetadata, entry: object):
        return StaticBallAdapter(metadata)

    register_adapter("static-ball", factory)
    try:
        output = tmp_path / "bench"
        assert main(["models", "benchmark", "--config", str(config_path),
                     "--out", str(output)]) == 0  # fmt: skip
    finally:
        unregister_adapter("static-ball")

    summary = json.loads((output / "benchmark.json").read_text())
    assert summary["frames"]["coverage_pass"] == 10
    assert summary["frames"]["dense_pass"] == 61
    full = summary["variants"]["full"]
    crop = summary["variants"]["crop"]
    assert full["coverage_pass"]["multi_ball"]["excess_detections_lower_bound"] == 10
    assert len(full["coverage_pass"]["static_clusters"]) == 1
    assert full["coverage_pass"]["static_clusters"][0]["box_xyxy"] == [10, 10, 20, 20]
    # The crop shifts the fixed box by the ROI origin in full-frame coordinates.
    assert crop["dense_pass"]["static_clusters"][0]["box_xyxy"] == [14, 14, 24, 24]
    window = full["dense_pass"]["shot_windows"][0]
    assert (window["start_sec"], window["end_sec"]) == (1.5, 3.5)
    # The static box is excluded; the moving ball covers every window frame.
    assert window["coverage"]["native"]["ratio"] == 1.0
    assert full["latency_cpu"]["frames"] == 3
    report = (output / "benchmark_report.md").read_text()
    assert "label-free proxies" in report
    for name in ("full", "crop"):
        assert (output / "videos" / f"{name}_segment_01.mp4").stat().st_size > 0
        assert (output / "sheets" / f"{name}_static_clusters.jpg").is_file()
    raw = json.loads((output / "detections_by_variant.json").read_text())
    assert len(raw["dense_pass"]["crop"]) == 61
