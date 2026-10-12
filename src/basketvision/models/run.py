"""Run a detector over PTS-mapped sampled frames and record auditable output."""

from __future__ import annotations

import json
import os
import resource
import shutil
import statistics
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from basketvision.errors import BasketVisionError
from basketvision.models.base import DetectorAdapter, PredictionResult, Roi
from basketvision.utils.files import sha256_file

_CLASS_COLOURS = {"sports ball": (255, 140, 0), "person": (80, 170, 255)}
_DEFAULT_COLOUR = (230, 230, 230)


class PredictionRunError(BasketVisionError):
    """Raised when a frame-prediction run cannot start or complete."""


def _load_frames_manifest(path: Path) -> dict[str, Any]:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        frames = manifest["frames"]
        manifest["source_video"]["id"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise PredictionRunError(
            f"Unable to read a valid frames manifest from '{path}': {exc}"
        ) from exc
    if not isinstance(frames, list) or not frames:
        raise PredictionRunError(f"Frames manifest '{path}' lists no frames.")
    return manifest


def _peak_rss_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports KiB.
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _mps_allocated_bytes(device: str) -> int | None:
    if device != "mps":
        return None
    import torch

    return int(torch.mps.driver_allocated_memory())


def _draw_overlay(
    image: Image.Image, result: PredictionResult, label: str
) -> Image.Image:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=18)
    for detection in result.detections:
        colour = _CLASS_COLOURS.get(detection.class_name, _DEFAULT_COLOUR)
        width = 4 if detection.class_name == "sports ball" else 2
        draw.rectangle(detection.bbox_xyxy, outline=colour, width=width)
        x1, y1 = detection.bbox_xyxy[:2]
        draw.text(
            (x1, max(0, y1 - 20)),
            f"{detection.class_name} {detection.detection_confidence:.2f}",
            fill=colour,
            font=font,
        )
    draw.rectangle((0, 0, 360, 28), fill=(0, 0, 0))
    draw.text((8, 4), label, fill="white", font=font)
    return canvas


def _summary(
    frame_records: list[dict[str, Any]],
    latencies_ms: list[float],
    wall_sec: float,
    classes: tuple[str, ...],
) -> dict[str, Any]:
    ordered = sorted(latencies_ms)

    def percentile(fraction: float) -> float:
        index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
        return ordered[index]

    per_class: dict[str, dict[str, Any]] = {}
    for class_name in classes:
        confidences = [
            detection["detection_confidence"]
            for record in frame_records
            for detection in record["detections"]
            if detection["class_name"] == class_name
        ]
        frames_with = sum(
            1
            for record in frame_records
            if any(d["class_name"] == class_name for d in record["detections"])
        )
        per_class[class_name] = {
            "detections": len(confidences),
            "frames_with_detection": frames_with,
            "max_confidence": max(confidences) if confidences else None,
            "median_confidence": statistics.median(confidences)
            if confidences
            else None,
        }
    return {
        "frame_count": len(frame_records),
        "per_class": per_class,
        "latency_ms": {
            "mean": statistics.fmean(ordered),
            "p50": percentile(0.5),
            "p95": percentile(0.95),
            "max": ordered[-1],
            "measures": "model forward incl. pre/post-processing; excludes JPEG decode",
        },
        "wall_time_sec": wall_sec,
        "throughput_fps": len(frame_records) / wall_sec if wall_sec > 0 else None,
    }


def predict_frames(
    detector: DetectorAdapter,
    frames_manifest_path: str | Path,
    output_directory: str | Path,
    *,
    write_overlays: bool = True,
    roi: Roi | None = None,
) -> Path:
    """Predict every frame of a TASK 003 manifest into a new output directory."""
    manifest_path = Path(frames_manifest_path)
    destination = Path(output_directory)
    if destination.exists():
        raise PredictionRunError(
            f"Output already exists; refusing to overwrite: '{destination}'."
        )
    manifest = _load_frames_manifest(manifest_path)
    frames_root = manifest_path.parent

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    try:
        overlay_dir = staging / "overlays"
        if write_overlays:
            overlay_dir.mkdir()
        frame_records: list[dict[str, Any]] = []
        latencies: list[float] = []
        started = time.perf_counter()
        for frame in manifest["frames"]:
            frame_path = frames_root / frame["path"]
            try:
                with Image.open(frame_path) as source:
                    image = source.convert("RGB")
            except OSError as exc:
                raise PredictionRunError(
                    f"Unable to read frame '{frame_path}': {exc}"
                ) from exc
            result = detector.predict(np.asarray(image), roi=roi)
            latencies.append(result.latency_ms)
            record = {
                "frame_id": frame["id"],
                "frame_path": frame_path.as_posix(),
                "source_time_sec": frame["source_time_sec"],
                "pts_time_sec": frame.get("pts_time_sec"),
                "frame_width_px": result.frame_width_px,
                "frame_height_px": result.frame_height_px,
                "latency_ms": result.latency_ms,
                "detections": [d.model_dump(mode="json") for d in result.detections],
            }
            if write_overlays:
                overlay_name = f"{frame['id']}.jpg"
                label = f"{frame['id']}  source {frame['source_time_sec']:.3f} s"
                _draw_overlay(image, result, label).save(
                    overlay_dir / overlay_name, format="JPEG", quality=85
                )
                record["overlay_path"] = f"overlays/{overlay_name}"
            frame_records.append(record)
        wall_sec = time.perf_counter() - started

        metadata = detector.metadata
        payload = {
            "schema_version": "1.0",
            "run": {
                "id": destination.name,
                "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            },
            "model": metadata.model_dump(mode="json"),
            "thresholds": {
                "min_detection_confidence": metadata.min_detection_confidence,
                "confident_detection_confidence": (
                    metadata.confident_detection_confidence
                ),
                "score_is_calibrated_probability": False,
            },
            "input": {
                "frames_manifest": manifest_path.as_posix(),
                "frames_manifest_sha256": sha256_file(manifest_path),
                "source_video": manifest["source_video"],
                "sampling": manifest.get("sampling"),
            },
            "bbox_convention": "pixel xyxy, top-left origin, source frame size",
            "roi": roi.model_dump() if roi else None,
            "resources": {
                "peak_rss_bytes": _peak_rss_bytes(),
                "mps_driver_allocated_bytes": _mps_allocated_bytes(metadata.device),
            },
            "summary": _summary(frame_records, latencies, wall_sec, metadata.classes),
            "frames": frame_records,
        }
        (staging / "detections.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination / "detections.json"
