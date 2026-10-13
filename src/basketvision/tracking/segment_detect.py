"""Dense detection pass over every native frame of a segment (TASK 012).

One FFmpeg decode feeds the approved detector (D015 operating point, content
ROI) and the camera-motion estimator. The result, ``segment_detections.json``,
is the input of the ball tracker, so tracking can be re-tuned without running
the model again.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from basketvision.annotation.schema import SourceVideo
from basketvision.annotation.storage import load_manifest
from basketvision.errors import BasketVisionError
from basketvision.models.base import DetectorAdapter, Roi
from basketvision.models.run import _mps_allocated_bytes, _peak_rss_bytes, _summary
from basketvision.tracking.camera_motion import CameraMotionEstimator
from basketvision.utils.files import sha256_file
from basketvision.video.decode import iter_frames
from basketvision.video.metadata import inspect_video
from basketvision.video.sampling import read_frame_timeline


class SegmentDetectError(BasketVisionError):
    """Raised when the segment detection pass cannot run."""


def detect_segment(
    detector: DetectorAdapter,
    source_path: str | Path,
    segments_path: str | Path,
    segment_id: str,
    output_directory: str | Path,
    *,
    content_roi: Roi,
    camera_downscale: int,
    progress: Callable[[str], None] | None = None,
) -> Path:
    destination = Path(output_directory)
    if destination.exists():
        raise SegmentDetectError(
            f"Output already exists; refusing to overwrite: '{destination}'."
        )
    source = Path(source_path)
    report = inspect_video(source)
    info = report["source_video"]
    width = int(report["probe"]["video_stream"]["width_px"])
    height = int(report["probe"]["video_stream"]["height_px"])
    if content_roi.x2 > width or content_roi.y2 > height:
        raise SegmentDetectError(f"content_roi exceeds the {width}x{height} frame.")
    selection = load_manifest(
        segments_path,
        SourceVideo(
            id=info["id"], path=info["path"], duration_sec=info["duration_sec"]
        ),
    )
    segment = next((s for s in selection.segments if s.id == segment_id), None)
    if segment is None:
        raise SegmentDetectError(f"Segment '{segment_id}' is not in the selection.")
    _, _, timeline = read_frame_timeline(source, ffprobe_executable="ffprobe")
    points = [
        p for p in timeline if segment.start_sec <= p.source_time_sec <= segment.end_sec
    ]
    if len(points) < 2:
        raise SegmentDetectError("The segment contains fewer than two frames.")

    camera = CameraMotionEstimator(content_roi, camera_downscale)
    records: list[dict[str, Any]] = []
    latencies: list[float] = []
    started = time.perf_counter()
    for count, (point, frame) in enumerate(
        iter_frames(source, points, width_px=width, height_px=height), start=1
    ):
        result = detector.predict(frame, roi=content_roi)
        shift = camera.update(frame)
        latencies.append(result.latency_ms)
        records.append(
            {
                "decode_index": point.decode_index,
                "source_time_sec": point.source_time_sec,
                "latency_ms": result.latency_ms,
                "camera_shift_px": None
                if shift is None
                else [round(shift.dx_px, 2), round(shift.dy_px, 2)],
                "camera_response": None if shift is None else round(shift.response, 4),
                "detections": [d.model_dump(mode="json") for d in result.detections],
            }
        )
        if progress is not None and count % 200 == 0:
            progress(f"{count}/{len(points)} frames")
    wall_sec = time.perf_counter() - started

    metadata = detector.metadata
    payload = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": metadata.model_dump(mode="json"),
        "thresholds": {
            "min_detection_confidence": metadata.min_detection_confidence,
            "confident_detection_confidence": metadata.confident_detection_confidence,
            "score_is_calibrated_probability": False,
        },
        "input": {
            "source_video": {
                **info,
                "frame_width_px": width,
                "frame_height_px": height,
            },
            "segments_path": Path(segments_path).as_posix(),
            "segments_sha256": sha256_file(Path(segments_path)),
        },
        "segment": {
            "id": segment.id,
            "start_sec": segment.start_sec,
            "end_sec": segment.end_sec,
        },
        "bbox_convention": "pixel xyxy, top-left origin, source frame size",
        "roi": content_roi.model_dump(),
        "camera_motion": {
            "method": "cv2.phaseCorrelate on the grayscale content picture",
            "downscale": camera_downscale,
            "convention": "content displacement from the previous frame, source px",
        },
        "resources": {
            "peak_rss_bytes": _peak_rss_bytes(),
            "mps_driver_allocated_bytes": _mps_allocated_bytes(metadata.device),
        },
        "summary": _summary(records, latencies, wall_sec, metadata.classes),
        "frames": records,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    try:
        (staging / "segment_detections.json").write_text(
            json.dumps(payload, indent=1) + "\n", encoding="utf-8"
        )
        os.replace(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination / "segment_detections.json"
