"""TASK 009 ball-detector benchmark without manual ball boxes.

One decode pass feeds every variant (crop / input size) of the configured
detector. Outputs are label-free diagnostics (see ``analysis``), latency and
memory, overlay videos and contact sheets for visual review, and a report.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import statistics
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
from pydantic import Field, ValidationError, model_validator

from basketvision.annotation.schema import GroundTruthManifest
from basketvision.config import ConfigError, Device, StrictConfig, load_models_config
from basketvision.errors import BasketVisionError
from basketvision.models import analysis
from basketvision.models.base import DetectorAdapter, Roi
from basketvision.models.registry import build_detector
from basketvision.models.run import _peak_rss_bytes
from basketvision.utils.files import sha256_file
from basketvision.utils.process import resolve_executable
from basketvision.video.decode import iter_frames
from basketvision.video.metadata import inspect_video
from basketvision.video.sampling import (
    FramePoint,
    read_frame_timeline,
    select_frame_points,
)

DEFAULT_BENCHMARK_CONFIG = Path("configs/benchmark.yaml")
_BALL_COLOUR = (255, 140, 0)
_STATIC_COLOUR = (200, 60, 255)


class BenchmarkError(BasketVisionError):
    """Raised when the benchmark configuration or inputs are unusable."""


class VariantConfig(StrictConfig):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_x-]{0,40}$")
    model: str | None = None
    roi: Literal["content"] | None = None
    input_shape: tuple[int, int] | None = None


class AnalysisConfig(StrictConfig):
    ball_class: str
    confidence_bands: list[float] = Field(min_length=1)
    multi_ball_min_confidence: float = Field(gt=0, lt=1)
    window_min_confidence: float = Field(gt=0, lt=1)
    sampling_rates_fps: list[float] = Field(min_length=1)
    shot_window_pre_release_sec: float = Field(ge=0)
    shot_window_post_anchor_sec: float = Field(ge=0)
    static_min_iou: float = Field(gt=0, le=1)
    static_max_gap_sec: float = Field(gt=0)
    static_min_duration_sec: float = Field(gt=0)
    static_max_center_shift_px: float = Field(gt=0)
    static_min_fill_ratio: float = Field(ge=0, le=1)


class BenchmarkConfig(StrictConfig):
    schema_version: Literal["1.0"]
    source_video: Path
    ground_truth: Path
    models_config: Path
    content_roi: Roi
    coverage_every_sec: float = Field(gt=0)
    dense_segment_id: str
    cpu_latency_frames: int = Field(ge=0)
    # Floor used for the benchmark only, so that low bands stay observable
    # independently of the production floor in models.yaml.
    min_detection_confidence: float | None = Field(default=None, gt=0, lt=1)
    overlay_video_width_px: int | None = Field(default=None, gt=0)
    analysis: AnalysisConfig
    variants: list[VariantConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_variant_names(self) -> BenchmarkConfig:
        names = [variant.name for variant in self.variants]
        if len(names) != len(set(names)):
            raise ValueError("variant names must be unique")
        return self


def load_benchmark_config(path: str | Path) -> BenchmarkConfig:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return BenchmarkConfig.model_validate(payload)
    except OSError as exc:
        raise ConfigError(f"Unable to read '{config_path}': {exc}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(f"Invalid benchmark config '{config_path}': {exc}") from exc


# --- drawing -----------------------------------------------------------------


def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


class _OverlayWriter:
    """Pipe RGB frames into an H.264 MP4 (debug visualization only)."""

    def __init__(self, path: Path, width: int, height: int, fps: float) -> None:
        ffmpeg = resolve_executable("ffmpeg", BenchmarkError)
        self.width, self.height = width, height
        self.process = subprocess.Popen(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "pipe:0",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )  # fmt: skip

    def write(self, image: Image.Image) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(image.tobytes())

    def close(self) -> None:
        assert self.process.stdin is not None and self.process.stderr is not None
        self.process.stdin.close()
        error = self.process.stderr.read().decode("utf-8", errors="replace")
        if self.process.wait() != 0:
            raise BenchmarkError(f"Overlay encoding failed: {error.strip()}")


def _even(value: float) -> int:
    return max(2, round(value / 2) * 2)


def _overlay_frame(
    base: Image.Image,
    scale: float,
    balls: list[dict[str, Any]],
    roi: Roi | None,
    static_boxes: list[tuple[int, int, int, int]],
    header: str,
    event_label: str | None,
) -> Image.Image:
    canvas = base.copy()
    draw = ImageDraw.Draw(canvas)
    font = _font(16)

    def scaled(box: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(round(value * scale) for value in box)

    if roi is not None:
        draw.rectangle(scaled((roi.x1, roi.y1, roi.x2, roi.y2)), outline=(90, 90, 90))
    for ball in balls:
        box = tuple(ball["bbox_xyxy"])
        is_static = any(analysis.iou(box, s) >= 0.3 for s in static_boxes)
        colour = _STATIC_COLOUR if is_static else _BALL_COLOUR
        x1, y1, x2, y2 = scaled(box)
        pad = 6
        draw.rectangle(
            (x1 - pad, y1 - pad, x2 + pad, y2 + pad), outline=colour, width=3
        )
        draw.text(
            (x1, max(0, y1 - pad - 18)),
            f"{ball['detection_confidence']:.2f}" + (" static" if is_static else ""),
            fill=colour,
            font=font,
        )
    draw.rectangle((0, 0, canvas.width, 24), fill=(0, 0, 0))
    draw.text((6, 3), header, fill="white", font=font)
    if event_label:
        draw.rectangle((0, 24, canvas.width, 48), fill=(0, 90, 0))
        draw.text((6, 27), event_label, fill="white", font=font)
    return canvas


def _crop_sheet(
    items: list[tuple[np.ndarray, tuple[int, int, int, int], str]],
    destination: Path,
    *,
    tile: int = 200,
    columns: int = 6,
) -> None:
    """Zoomed crops around boxes so a reviewer can judge small balls."""
    if not items:
        return
    rows = (len(items) + columns - 1) // columns
    label_height = 22
    sheet = Image.new(
        "RGB", (columns * tile, rows * (tile + label_height)), (20, 20, 20)
    )
    draw = ImageDraw.Draw(sheet)
    font = _font(14)
    for index, (frame, box, label) in enumerate(items):
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        half = max(40, 2.5 * max(x2 - x1, y2 - y1))
        height, width = frame.shape[:2]
        left = int(max(0, min(width - 2 * half, cx - half)))
        top = int(max(0, min(height - 2 * half, cy - half)))
        size = int(2 * half)
        crop = Image.fromarray(frame[top : top + size, left : left + size])
        factor = tile / max(crop.width, crop.height)
        crop = crop.resize((tile, tile), Image.Resampling.LANCZOS)
        crop_draw = ImageDraw.Draw(crop)
        crop_draw.rectangle(
            (
                (x1 - left) * factor - 3,
                (y1 - top) * factor - 3,
                (x2 - left) * factor + 3,
                (y2 - top) * factor + 3,
            ),
            outline=_BALL_COLOUR,
            width=2,
        )
        column, row = index % columns, index // columns
        sheet.paste(crop, (column * tile, row * (tile + label_height)))
        draw.text(
            (column * tile + 4, row * (tile + label_height) + tile + 3),
            label,
            fill="white",
            font=font,
        )
    sheet.save(destination, format="JPEG", quality=88)


# --- run ---------------------------------------------------------------------


def _encode(frame: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(frame).save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


def _decode(payload: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(payload)) as image:
        return np.asarray(image.convert("RGB"))


def _ball_records(result: Any, ball_class: str) -> tuple[list[dict[str, Any]], int]:
    balls = [
        d.model_dump(mode="json")
        for d in result.detections
        if d.class_name == ball_class
    ]
    persons = sum(1 for d in result.detections if d.class_name != ball_class)
    return balls, persons


def _frames_for_analysis(records: list[dict[str, Any]]) -> list[analysis.FrameBalls]:
    return [
        analysis.FrameBalls(
            time_sec=record["source_time_sec"],
            balls=tuple(
                analysis.BallDetection(b["detection_confidence"], tuple(b["bbox_xyxy"]))
                for b in record["balls"]
            ),
        )
        for record in records
    ]


def _latency_summary(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    ordered = sorted(values)
    return {
        "frames": len(ordered),
        "mean_ms": statistics.fmean(ordered),
        "p50_ms": ordered[len(ordered) // 2],
        "p95_ms": ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))],
    }


def _shot_windows(
    ground_truth: GroundTruthManifest, config: AnalysisConfig
) -> list[dict[str, Any]]:
    windows = []
    for event in ground_truth.annotations:
        start_ref = (
            event.shot_release_sec
            if event.shot_release_sec is not None
            else event.anchor_sec
        )
        windows.append(
            {
                "event_id": event.event_id,
                "label": event.label.value,
                "segment_id": event.segment_id,
                "shot_release_sec": event.shot_release_sec,
                "rim_crossing_sec": event.rim_crossing_sec,
                "anchor_sec": event.anchor_sec,
                "start_sec": max(0.0, start_ref - config.shot_window_pre_release_sec),
                "end_sec": event.anchor_sec + config.shot_window_post_anchor_sec,
            }
        )
    return windows


def _analyse(
    records: list[dict[str, Any]],
    config: AnalysisConfig,
    windows: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    frames = _frames_for_analysis(records)
    clusters = analysis.static_clusters(
        frames,
        min_iou=config.static_min_iou,
        max_gap_sec=config.static_max_gap_sec,
        min_duration_sec=config.static_min_duration_sec,
        max_center_shift_px=config.static_max_center_shift_px,
        min_fill_ratio=config.static_min_fill_ratio,
    )
    static_boxes = [c.anchor_box for c in clusters]
    static_detections = sum(c.detections for c in clusters)
    total_detections = sum(len(f.balls) for f in frames)
    result: dict[str, Any] = {
        "frames": len(frames),
        "confidence_bands": analysis.confidence_bands(frames, config.confidence_bands),
        "multi_ball": analysis.multi_ball_excess(
            frames, config.multi_ball_min_confidence
        ),
        "static_clusters": [
            {
                "first_sec": c.first_sec,
                "last_sec": c.last_sec,
                "duration_sec": c.duration_sec,
                "box_xyxy": list(c.anchor_box),
                "detections": c.detections,
                "max_center_shift_px": c.max_center_shift_px,
                "median_confidence": statistics.median(c.confidences),
            }
            for c in clusters
        ],
        "static_detections": static_detections,
        "static_detection_ratio": (
            static_detections / total_detections if total_detections else 0.0
        ),
    }
    if windows is not None:
        shot_results = []
        for window in windows:
            in_window = [
                f
                for f in frames
                if window["start_sec"] <= f.time_sec <= window["end_sec"]
            ]
            by_rate = {
                "native": analysis.window_coverage(
                    in_window,
                    window["start_sec"],
                    window["end_sec"],
                    min_confidence=config.window_min_confidence,
                    exclude=static_boxes,
                )
            }
            for fps in config.sampling_rates_fps:
                by_rate[f"{fps:g}fps"] = analysis.window_coverage(
                    analysis.subsample(in_window, fps),
                    window["start_sec"],
                    window["end_sec"],
                    min_confidence=config.window_min_confidence,
                    exclude=static_boxes,
                )
            shot_results.append({**window, "coverage": by_rate})
        result["shot_windows"] = shot_results
    return result


def _select_dense_points(
    points: list[FramePoint], ground_truth: GroundTruthManifest, segment_id: str
) -> tuple[list[FramePoint], float, float]:
    segment = next((s for s in ground_truth.segments if s.id == segment_id), None)
    if segment is None:
        raise BenchmarkError(f"Segment '{segment_id}' is not in the ground truth.")
    dense = [
        p for p in points if segment.start_sec <= p.source_time_sec <= segment.end_sec
    ]
    return dense, segment.start_sec, segment.end_sec


def run_benchmark(config_path: str | Path, output_directory: str | Path) -> Path:
    config = load_benchmark_config(config_path)
    destination = Path(output_directory)
    if destination.exists():
        raise BenchmarkError(
            f"Output already exists; refusing to overwrite: '{destination}'."
        )
    models_config = load_models_config(config.models_config)

    report = inspect_video(config.source_video)
    source = report["source_video"]
    width = int(report["probe"]["video_stream"]["width_px"])
    height = int(report["probe"]["video_stream"]["height_px"])
    try:
        ground_truth = GroundTruthManifest.model_validate_json(
            config.ground_truth.read_text(encoding="utf-8")
        )
    except (OSError, ValidationError) as exc:
        raise BenchmarkError(f"Unable to load ground truth: {exc}") from exc
    if ground_truth.source_video.id != source["id"]:
        raise BenchmarkError("The ground truth belongs to a different source video.")
    roi = config.content_roi
    if roi.x2 > width or roi.y2 > height:
        raise BenchmarkError(f"content_roi exceeds the {width}x{height} frame.")

    _, _, points = read_frame_timeline(
        config.source_video, ffprobe_executable="ffprobe"
    )
    coverage_points = [
        point
        for _, point in select_frame_points(
            points,
            duration_sec=float(source["duration_sec"]),
            every_sec=config.coverage_every_sec,
        )
    ]
    dense_points, dense_start, dense_end = _select_dense_points(
        points, ground_truth, config.dense_segment_id
    )
    windows = _shot_windows(ground_truth, config.analysis)

    detectors: dict[str, DetectorAdapter] = {}
    variant_rois: dict[str, Roi | None] = {}
    for variant in config.variants:
        detectors[variant.name] = build_detector(
            models_config,
            variant.model,
            input_shape=variant.input_shape,
            min_detection_confidence=config.min_detection_confidence,
        )
        variant_rois[variant.name] = roi if variant.roi == "content" else None

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    try:
        (staging / "sheets").mkdir()
        (staging / "videos").mkdir()
        ball_class = config.analysis.ball_class
        passes: dict[str, dict[str, list[dict[str, Any]]]] = {}
        latencies: dict[str, list[float]] = {v.name: [] for v in config.variants}
        # Coverage frames are kept JPEG-compressed (~0.3 MB instead of ~10 MB
        # each) for crop sheets and the CPU latency subset.
        kept_frames: dict[int, bytes] = {}
        wall: dict[str, float] = {}

        # Pass 1: whole video at the coverage interval.
        coverage: dict[str, list[dict[str, Any]]] = {
            v.name: [] for v in config.variants
        }
        started = time.perf_counter()
        for point, frame in iter_frames(
            config.source_video, coverage_points, width_px=width, height_px=height
        ):
            kept_frames[point.decode_index] = _encode(frame)
            for variant in config.variants:
                result = detectors[variant.name].predict(
                    frame, roi=variant_rois[variant.name]
                )
                latencies[variant.name].append(result.latency_ms)
                balls, persons = _ball_records(result, ball_class)
                coverage[variant.name].append(
                    {
                        "decode_index": point.decode_index,
                        "source_time_sec": point.source_time_sec,
                        "balls": balls,
                        "person_count": persons,
                        "latency_ms": result.latency_ms,
                    }
                )
        wall["coverage"] = time.perf_counter() - started
        passes["coverage"] = coverage
        coverage_static = {
            name: [
                tuple(c["box_xyxy"])
                for c in _analyse(records, config.analysis, None)["static_clusters"]
            ]
            for name, records in coverage.items()
        }

        # Pass 2: every native frame of the dense segment, with overlay videos.
        dense: dict[str, list[dict[str, Any]]] = {v.name: [] for v in config.variants}
        scale = (config.overlay_video_width_px or width) / width
        video_size = (_even(width * scale), _even(height * scale))
        scale = video_size[0] / width
        native_fps = (len(dense_points) - 1) / (
            dense_points[-1].source_time_sec - dense_points[0].source_time_sec
        )
        writers = {
            v.name: _OverlayWriter(
                staging / "videos" / f"{v.name}_{config.dense_segment_id}.mp4",
                *video_size,
                native_fps,
            )
            for v in config.variants
        }
        started = time.perf_counter()
        try:
            for point, frame in iter_frames(
                config.source_video, dense_points, width_px=width, height_px=height
            ):
                base = Image.fromarray(frame).resize(
                    video_size, Image.Resampling.BILINEAR
                )
                event_label = next(
                    (
                        f"GT {w['event_id']} {w['label']}: release "
                        f"{w['shot_release_sec']} s, anchor {w['anchor_sec']} s"
                        for w in windows
                        if w["start_sec"] <= point.source_time_sec <= w["end_sec"]
                    ),
                    None,
                )
                for variant in config.variants:
                    result = detectors[variant.name].predict(
                        frame, roi=variant_rois[variant.name]
                    )
                    latencies[variant.name].append(result.latency_ms)
                    balls, persons = _ball_records(result, ball_class)
                    dense[variant.name].append(
                        {
                            "decode_index": point.decode_index,
                            "source_time_sec": point.source_time_sec,
                            "balls": balls,
                            "person_count": persons,
                            "latency_ms": result.latency_ms,
                        }
                    )
                    header = (
                        f"{variant.name}  source {point.source_time_sec:8.3f} s  "
                        f"local {point.source_time_sec - dense_start:7.3f} s"
                    )
                    writers[variant.name].write(
                        _overlay_frame(
                            base,
                            scale,
                            balls,
                            variant_rois[variant.name],
                            coverage_static[variant.name],
                            header,
                            event_label,
                        )
                    )
        finally:
            for writer in writers.values():
                writer.close()
        wall["dense"] = time.perf_counter() - started
        passes["dense"] = dense

        # CPU latency on a small subset, for the MPS/CPU comparison.
        cpu_latency: dict[str, dict[str, float] | None] = {}
        subset = sorted(kept_frames)[: config.cpu_latency_frames]
        for variant in config.variants:
            if not subset:
                cpu_latency[variant.name] = None
                continue
            cpu_detector = build_detector(
                models_config,
                variant.model,
                device=Device.CPU,
                input_shape=variant.input_shape,
                min_detection_confidence=config.min_detection_confidence,
            )
            values = [
                cpu_detector.predict(
                    _decode(kept_frames[i]), roi=variant_rois[variant.name]
                ).latency_ms
                for i in subset
            ]
            cpu_latency[variant.name] = _latency_summary(values)
            del cpu_detector

        # Analysis and visual sheets.
        results: dict[str, Any] = {}
        for variant in config.variants:
            name = variant.name
            coverage_analysis = _analyse(
                passes["coverage"][name], config.analysis, None
            )
            dense_analysis = _analyse(passes["dense"][name], config.analysis, windows)
            static_boxes = [
                tuple(c["box_xyxy"]) for c in coverage_analysis["static_clusters"]
            ]

            stratified: list[tuple[np.ndarray, tuple[int, int, int, int], str]] = []
            candidates = [
                (record, ball)
                for record in passes["coverage"][name]
                for ball in record["balls"]
                if not any(
                    analysis.iou(tuple(ball["bbox_xyxy"]), s) >= 0.3
                    for s in static_boxes
                )
            ]
            bands = [0.15, 0.3, 0.5, 0.7, 1.01]
            for low, high in pairwise(bands):
                band = [
                    c for c in candidates if low <= c[1]["detection_confidence"] < high
                ]
                step = max(1, len(band) // 6)
                for record, ball in band[::step][:6]:
                    stratified.append(
                        (
                            _decode(kept_frames[record["decode_index"]]),
                            tuple(ball["bbox_xyxy"]),
                            f"{record['source_time_sec']:.1f}s c={ball['detection_confidence']:.2f}",
                        )
                    )
            _crop_sheet(
                stratified, staging / "sheets" / f"{name}_ball_crops_by_confidence.jpg"
            )

            static_items = []
            for cluster in coverage_analysis["static_clusters"][:18]:
                record = min(
                    passes["coverage"][name],
                    key=lambda r: abs(r["source_time_sec"] - cluster["first_sec"]),
                )
                static_items.append(
                    (
                        _decode(kept_frames[record["decode_index"]]),
                        tuple(cluster["box_xyxy"]),
                        f"{cluster['first_sec']:.0f}-{cluster['last_sec']:.0f}s n={cluster['detections']}",
                    )
                )
            _crop_sheet(
                static_items, staging / "sheets" / f"{name}_static_clusters.jpg"
            )

            detector = detectors[name]
            results[name] = {
                "variant": variant.model_dump(mode="json"),
                "roi": variant_rois[name].model_dump() if variant_rois[name] else None,
                "model": detector.metadata.model_dump(mode="json"),
                "latency_mps_or_active": _latency_summary(latencies[name]),
                "latency_cpu": cpu_latency[name],
                "coverage_pass": coverage_analysis,
                "dense_pass": dense_analysis,
            }

        raw = {
            "coverage_pass": passes["coverage"],
            "dense_pass": passes["dense"],
        }
        (staging / "detections_by_variant.json").write_text(json.dumps(raw) + "\n")
        summary = {
            "schema_version": "1.0",
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "config": json.loads(config.model_dump_json()),
            "config_sha256": sha256_file(Path(config_path)),
            "source_video": source,
            "ground_truth_sha256": sha256_file(config.ground_truth),
            "frames": {
                "coverage_pass": len(coverage_points),
                "dense_pass": len(dense_points),
                "dense_segment": [dense_start, dense_end],
                "dense_native_fps": native_fps,
            },
            "wall_time_sec": wall,
            "peak_rss_bytes": _peak_rss_bytes(),
            "shot_windows": windows,
            "metrics_disclaimer": (
                "No ball boxes are labelled: all figures are label-free proxies, "
                "not precision/recall. Confidence is not a calibrated probability."
            ),
            "variants": results,
        }
        (staging / "benchmark.json").write_text(json.dumps(summary, indent=2) + "\n")
        (staging / "benchmark_report.md").write_text(_report(summary))
        os.replace(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination / "benchmark_report.md"


# --- report ------------------------------------------------------------------


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.0f}%"


def _seconds(value: float | None) -> str:
    return "n/a" if value is None else f"{value:g} s"


def _fp_table(variants: dict[str, Any], names: list[str], key: str) -> list[str]:
    lines = [
        "| Variant | Ball detections | Excess in multi-ball frames (≥ k−1) | Static clusters | Detections in static clusters |",
        "|---|---|---|---|---|",
    ]
    for name in names:
        c = variants[name][key]
        mb = c["multi_ball"]
        lines.append(
            f"| `{name}` | {mb['detections']} (≥{mb['min_confidence']:g}) | "
            f"{mb['excess_detections_lower_bound']} ({_pct(mb['excess_ratio_lower_bound'])}) | "
            f"{len(c['static_clusters'])} | {c['static_detections']} ({_pct(c['static_detection_ratio'])}) |"
        )
    return lines


def render_report(benchmark_json: str | Path) -> str:
    """Re-render the Markdown report from a saved ``benchmark.json``."""
    return _report(json.loads(Path(benchmark_json).read_text(encoding="utf-8")))


def _report(summary: dict[str, Any]) -> str:
    variants = summary["variants"]
    names = list(variants)
    lines = [
        "# TASK 009 — Ball detector benchmark (label-free)",
        "",
        f"Created {summary['created_at_utc']} on source `{summary['source_video']['id']}` "
        f"({summary['source_video']['duration_sec']:.1f} s).",
        "",
        f"> {summary['metrics_disclaimer']}",
        "",
        f"- Coverage pass: {summary['frames']['coverage_pass']} frames, one every "
        f"{summary['config']['coverage_every_sec']} s over the whole video.",
        f"- Dense pass: all {summary['frames']['dense_pass']} native frames of "
        f"`{summary['config']['dense_segment_id']}` "
        f"({summary['frames']['dense_segment'][0]:.1f}–{summary['frames']['dense_segment'][1]:.1f} s, "
        f"≈{summary['frames']['dense_native_fps']:.1f} fps).",
        "",
        "## Variants and cost",
        "",
        "| Variant | Region | Model input | Latency MPS mean / p95 | Latency CPU mean |",
        "|---|---|---|---|---|",
    ]
    for name in names:
        v = variants[name]
        roi = v["roi"]
        region = (
            "full frame"
            if roi is None
            else f"crop {roi['x2'] - roi['x1']}×{roi['y2'] - roi['y1']}"
        )
        shape = v["variant"]["input_shape"]
        model_input = "576×576 (native)" if shape is None else f"{shape[0]}×{shape[1]}"
        mps = v["latency_mps_or_active"]
        cpu = v["latency_cpu"]
        lines.append(
            f"| `{name}` | {region} | {model_input} | {mps['mean_ms']:.0f} / {mps['p95_ms']:.0f} ms | "
            + (f"{cpu['mean_ms']:.0f} ms (n={cpu['frames']})" if cpu else "n/a")
            + " |"
        )
    lines += [
        "",
        "## Whole video (coverage pass)",
        "",
        "Frames with at least one ball detection, by minimum confidence:",
        "",
        "| Variant | "
        + " | ".join(
            f"≥{b['min_confidence']:g}"
            for b in variants[names[0]]["coverage_pass"]["confidence_bands"]
        )
        + " |",
        "|---|" + "---|" * len(variants[names[0]]["coverage_pass"]["confidence_bands"]),
    ]
    for name in names:
        bands = variants[name]["coverage_pass"]["confidence_bands"]
        lines.append(
            f"| `{name}` | "
            + " | ".join(
                f"{b['frames_with_ball']} ({_pct(b['frames_with_ball_ratio'])})"
                for b in bands
            )
            + " |"
        )
    lines += [
        "",
        "False-positive indicators (lower bounds / candidates, not FP rates):",
        "",
    ]
    lines += _fp_table(variants, names, "coverage_pass")
    first_bands = variants[names[0]]["dense_pass"]["confidence_bands"]
    lines += [
        "",
        "## Dense segment (every native frame)",
        "",
        "| Variant | "
        + " | ".join(f"≥{b['min_confidence']:g}" for b in first_bands)
        + " |",
        "|---|" + "---|" * len(first_bands),
    ]
    for name in names:
        bands = variants[name]["dense_pass"]["confidence_bands"]
        lines.append(
            f"| `{name}` | "
            + " | ".join(
                f"{b['frames_with_ball']} ({_pct(b['frames_with_ball_ratio'])})"
                for b in bands
            )
            + " |"
        )
    lines += ["", "False-positive indicators on the dense segment:", ""]
    lines += _fp_table(variants, names, "dense_pass")
    lines += [
        "",
        "## Annotated shots (dense pass, native frames)",
        "",
        "Share of frames in each window with a non-static ball detection, and the "
        "longest stretch without one. Windows run from release − "
        f"{summary['config']['analysis']['shot_window_pre_release_sec']} s to anchor + "
        f"{summary['config']['analysis']['shot_window_post_anchor_sec']} s; annotated "
        "timestamps have 1 s resolution. Coverage does not prove the box is the shot ball — "
        "check the overlay video.",
        "",
    ]
    for window_index, window in enumerate(summary["shot_windows"]):
        lines += [
            f"### {window['event_id']} — {window['label']} "
            f"(release {_seconds(window['shot_release_sec'])}, rim "
            f"{_seconds(window['rim_crossing_sec'])}, anchor {_seconds(window['anchor_sec'])})",
            "",
            "| Variant | Rate | Frames with ball | Longest gap |",
            "|---|---|---|---|",
        ]
        for name in names:
            coverage = variants[name]["dense_pass"]["shot_windows"][window_index][
                "coverage"
            ]
            for rate, values in coverage.items():
                lines.append(
                    f"| `{name}` | {rate} | {values['frames_with_ball']}/{values['frames']} "
                    f"({_pct(values['ratio'])}) | {values['longest_gap_without_ball_sec']:.2f} s |"
                )
        lines.append("")
    lines += [
        "## Files to review",
        "",
        "- `videos/<variant>_<segment>.mp4`: native-rate overlay of the dense segment "
        "(orange = ball box, enlarged for visibility; green bar = annotated shot window; "
        "header shows source and segment-local time). Timing in the MP4 is nominal; "
        "the header carries the real PTS time.",
        "- `sheets/<variant>_ball_crops_by_confidence.jpg`: zoomed crops of non-static "
        "ball detections, stratified by confidence band.",
        "- `sheets/<variant>_static_clusters.jpg`: boxes that stayed in place for "
        f"≥{summary['config']['analysis']['static_min_duration_sec']} s (likely scene objects).",
        "- `benchmark.json`, `detections_by_variant.json`: all numbers and raw ball boxes.",
        "",
    ]
    return "\n".join(lines)
