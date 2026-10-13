"""Run hoop propagation on one segment of the source video (TASK 011).

Outputs, written to a staging directory and moved into place at the end:

* ``hoop_track.json`` — config, inputs (with SHA-256), per-frame records,
  summary and leave-one-out keyframe check;
* ``report.md`` — the summary for review;
* ``timeline.png`` — status band and scores over the segment;
* ``hoop_track.mp4`` — overlay video of every native frame (optional).
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import tempfile
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import ValidationError

from basketvision.annotation.hoop import HoopRoiManifest, HoopStatus
from basketvision.annotation.storage import load_manifest
from basketvision.errors import BasketVisionError
from basketvision.models.analysis import iou
from basketvision.tracking.hoop_propagation import (
    FrameRef,
    HoopTrackFrame,
    HoopTrackingConfig,
    TrackStatus,
    load_hoop_tracking_config,
    prepare_frame,
    track_hoop,
)
from basketvision.utils.files import atomic_write_text, sha256_file
from basketvision.video.decode import iter_frames
from basketvision.video.metadata import inspect_video
from basketvision.video.overlay import OverlayWriter, even_size
from basketvision.video.sampling import FramePoint, read_frame_timeline

_COLOURS = {
    TrackStatus.ANNOTATED: (40, 220, 90),
    TrackStatus.PROPAGATED: (40, 200, 230),
    TrackStatus.NOT_VISIBLE: (230, 200, 40),
    TrackStatus.UNKNOWN: (230, 60, 60),
}
_MANUAL_COLOUR = (255, 255, 255)
_TRAIL_FRAMES = 20


class HoopTrackError(BasketVisionError):
    """Raised when hoop propagation cannot run on the given inputs."""


def _box(roi: Any) -> tuple[int, int, int, int]:
    return (roi.x1, roi.y1, roi.x2, roi.y2)


def _centre(roi: Any) -> tuple[float, float]:
    return ((roi.x1 + roi.x2) / 2, (roi.y1 + roi.y2) / 2)


def _durations(records: list[HoopTrackFrame], end_sec: float) -> list[float]:
    times = [r.source_time_sec for r in records]
    return [b - a for a, b in pairwise(times)] + [max(0.0, end_sec - times[-1])]


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))]


def _spans(
    records: list[HoopTrackFrame], durations: list[float]
) -> list[dict[str, Any]]:
    """Contiguous runs of unknown frames with their reasons."""
    spans: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for record, duration in zip(records, durations, strict=True):
        if record.status is TrackStatus.UNKNOWN:
            assert record.reason is not None
            if current is None:
                current = {
                    "start_sec": record.source_time_sec,
                    "end_sec": record.source_time_sec + duration,
                    "frames": 0,
                    "reasons": Counter(),
                }
                spans.append(current)
            current["end_sec"] = record.source_time_sec + duration
            current["frames"] += 1
            current["reasons"][record.reason.value] += 1
        else:
            current = None
    for span in spans:
        span["start_sec"] = round(span["start_sec"], 3)
        span["end_sec"] = round(span["end_sec"], 3)
        span["reasons"] = dict(span["reasons"].most_common())
    return spans


def summarize(
    records: list[HoopTrackFrame],
    manifest: HoopRoiManifest,
    start_sec: float,
    end_sec: float,
) -> dict[str, Any]:
    durations = _durations(records, end_sec)
    seconds: Counter[str] = Counter()
    frames: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    reason_seconds: Counter[str] = Counter()
    manual_visible_now_unknown = newly_boxed = 0.0
    for record, duration in zip(records, durations, strict=True):
        seconds[record.status.value] += duration
        frames[record.status.value] += 1
        manual = manifest.entry_at(record.source_time_sec)
        if record.status is TrackStatus.UNKNOWN:
            assert record.reason is not None
            reasons[record.reason.value] += 1
            reason_seconds[record.reason.value] += duration
            if manual is not None and manual.status is HoopStatus.VISIBLE:
                manual_visible_now_unknown += duration
        elif record.status is TrackStatus.PROPAGATED and manual is None:
            newly_boxed += duration
    propagated = [r for r in records if r.status is TrackStatus.PROPAGATED]
    scores = [r.score for r in propagated if r.score is not None]
    anchor_scores = [r.anchor_score for r in propagated if r.anchor_score is not None]
    offsets = [
        r.offset_from_manual_px for r in records if r.offset_from_manual_px is not None
    ]

    def stats(values: list[float]) -> dict[str, float] | None:
        if not values:
            return None
        return {
            "min": round(min(values), 4),
            "p05": round(_quantile(values, 0.05), 4),
            "median": round(statistics.median(values), 4),
            "p95": round(_quantile(values, 0.95), 4),
            "max": round(max(values), 4),
        }

    manual = manifest.coverage(start_sec, end_sec)
    return {
        "frames": len(records),
        "frames_by_status": dict(frames),
        "seconds_by_status": {k: round(v, 3) for k, v in seconds.items()},
        "box_seconds": round(
            seconds[TrackStatus.ANNOTATED.value]
            + seconds[TrackStatus.PROPAGATED.value],
            3,
        ),
        "manual_coverage_seconds": {k: round(v, 3) for k, v in manual.items()},
        "newly_boxed_seconds": round(newly_boxed, 3),
        "manual_visible_now_unknown_seconds": round(manual_visible_now_unknown, 3),
        "unknown_frames_by_reason": dict(reasons.most_common()),
        "unknown_seconds_by_reason": {
            k: round(v, 3) for k, v in reason_seconds.most_common()
        },
        "reacquisitions": sum(1 for r in propagated if r.reacquired),
        "propagated_score": stats(scores),
        "propagated_anchor_score": stats(anchor_scores),
        "offset_from_manual_box_px": stats(offsets),
        "unknown_spans": _spans(records, durations),
    }


def leave_one_out(
    frame_refs: list[FrameRef],
    frames: list[np.ndarray],
    manifest: HoopRoiManifest,
    config: HoopTrackingConfig,
    full: list[HoopTrackFrame],
) -> dict[str, Any]:
    """Hide each keyframe in turn and compare the propagated box with it.

    The keyframe boxes are not independent ground truth (the draft was itself
    made with template matching and accepted by eye), so this measures
    agreement between neighbouring keyframes through propagation.
    """
    rows: list[dict[str, Any]] = []
    for index, record in enumerate(full):
        if record.status is not TrackStatus.ANNOTATED:
            continue
        assert record.anchor_id is not None and record.box is not None
        entry_id = record.anchor_id
        hidden = track_hoop(
            frame_refs, frames, manifest, config, exclude_ids=frozenset({entry_id})
        )[index]
        row: dict[str, Any] = {
            "entry_id": entry_id,
            "source_time_sec": record.source_time_sec,
            "status": hidden.status.value,
            "reason": hidden.reason.value if hidden.reason else None,
            "from_anchor": hidden.anchor_id,
            "centre_error_px": None,
            "iou": None,
        }
        if hidden.box is not None:
            a, b = _centre(hidden.box), _centre(record.box)
            row["centre_error_px"] = round(float(np.hypot(a[0] - b[0], a[1] - b[1])), 1)
            row["iou"] = round(iou(_box(hidden.box), _box(record.box)), 3)
        rows.append(row)
    errors = [r["centre_error_px"] for r in rows if r["centre_error_px"] is not None]
    return {
        "keyframes": len(rows),
        "with_box": len(errors),
        "centre_error_px_median": round(statistics.median(errors), 1)
        if errors
        else None,
        "centre_error_px_max": max(errors) if errors else None,
        "rows": rows,
    }


# --- drawing -----------------------------------------------------------------


def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def _overlay(
    base: Image.Image,
    scale: float,
    record: HoopTrackFrame,
    manual_box: tuple[int, int, int, int] | None,
    trail: list[tuple[float, float]],
    header: str,
) -> Image.Image:
    canvas = base.copy()
    draw = ImageDraw.Draw(canvas)
    colour = _COLOURS[record.status]
    if manual_box is not None:
        draw.rectangle(
            tuple(round(v * scale) for v in manual_box), outline=_MANUAL_COLOUR, width=1
        )
    if len(trail) > 1:
        draw.line([(x * scale, y * scale) for x, y in trail], fill=colour, width=2)
    if record.box is not None:
        width = 4 if record.status is TrackStatus.ANNOTATED else 2
        draw.rectangle(
            tuple(round(v * scale) for v in _box(record.box)),
            outline=colour,
            width=width,
        )
    if record.status is TrackStatus.ANNOTATED:
        text = f"{record.anchor_id}: KEYFRAME ({record.side.value})"
    elif record.status is TrackStatus.PROPAGATED:
        text = (
            f"propagated from {record.anchor_id}  score {record.score:.2f}  "
            f"keyframe-score {record.anchor_score:.2f}"
        )
        if record.reacquired:
            text += "  REACQUIRED"
    elif record.status is TrackStatus.NOT_VISIBLE:
        text = f"{record.anchor_id}: hoop not visible (manual)"
    else:
        assert record.reason is not None
        text = f"UNKNOWN: {record.reason.value}"
    if record.offset_from_manual_px is not None:
        text += f"  offset from manual {record.offset_from_manual_px:.0f} px"
    font = _font(16)
    draw.rectangle((0, 0, canvas.width, 48), fill=(0, 0, 0))
    draw.text((6, 3), header, fill="white", font=font)
    draw.text((6, 26), text, fill=colour, font=font)
    return canvas


def render_timeline(
    records: list[HoopTrackFrame],
    start_sec: float,
    end_sec: float,
    config: HoopTrackingConfig,
    path: Path,
    *,
    width_px: int = 1600,
) -> None:
    """Status band over time with running and keyframe scores below it."""
    height, band, plot_top, plot_bottom, left = 300, (40, 80), 110, 270, 50
    image = Image.new("RGB", (width_px, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    font = _font(13)
    span = max(end_sec - start_sec, 1e-9)

    def x_of(t: float) -> float:
        return left + (t - start_sec) / span * (width_px - left - 10)

    def y_of(score: float) -> float:
        return plot_bottom - max(0.0, score) * (plot_bottom - plot_top)

    times = [r.source_time_sec for r in records] + [end_sec]
    for record, t0, t1 in zip(records, times, times[1:], strict=False):
        draw.rectangle(
            (x_of(t0), band[0], x_of(t1), band[1]), fill=_COLOURS[record.status]
        )
    for record in records:
        if record.status is TrackStatus.ANNOTATED:
            x = x_of(record.source_time_sec)
            draw.line((x, band[0] - 6, x, band[1] + 6), fill=(0, 0, 0), width=2)
    for threshold in (config.min_score, config.min_anchor_score):
        draw.line(
            (left, y_of(threshold), width_px - 10, y_of(threshold)),
            fill=(200, 200, 200),
        )
        draw.text(
            (4, y_of(threshold) - 7),
            f"{threshold:.2f}",
            fill=(120, 120, 120),
            font=font,
        )
    for key, colour in (("anchor_score", (240, 140, 0)), ("score", (30, 90, 200))):
        points = [
            (x_of(r.source_time_sec), y_of(getattr(r, key)))
            for r in records
            if r.status is TrackStatus.PROPAGATED
        ]
        for point in points:
            draw.point(point, fill=colour)
    for second in range(int(np.ceil(start_sec)), int(end_sec) + 1, 5):
        x = x_of(second)
        draw.line((x, band[1], x, band[1] + 4), fill=(0, 0, 0))
        draw.text((x - 8, plot_bottom + 8), f"{second}s", fill=(0, 0, 0), font=font)
    legend = (
        "green keyframe | cyan propagated | yellow not visible | red unknown | "
        "dots: blue score, orange keyframe-score (propagated frames)"
    )
    draw.text((left, 8), legend, fill=(0, 0, 0), font=font)
    image.save(path)


def _render_video(
    source_path: Path,
    points: list[FramePoint],
    records: list[HoopTrackFrame],
    manifest: HoopRoiManifest,
    segment_id: str,
    start_sec: float,
    width_px: int,
    path: Path,
) -> None:
    scale = width_px / manifest.frame_width_px
    size = (even_size(width_px), even_size(manifest.frame_height_px * scale))
    scale = size[0] / manifest.frame_width_px
    fps = (len(points) - 1) / (points[-1].source_time_sec - points[0].source_time_sec)
    by_index = {r.decode_index: r for r in records}
    trail: list[tuple[float, float]] = []
    writer = OverlayWriter(path, *size, fps)
    try:
        for point, frame in iter_frames(
            source_path,
            points,
            width_px=manifest.frame_width_px,
            height_px=manifest.frame_height_px,
        ):
            record = by_index[point.decode_index]
            if record.box is None:
                trail = []
            else:
                trail = [*trail, _centre(record.box)][-_TRAIL_FRAMES:]
            manual = manifest.entry_at(point.source_time_sec)
            manual_box = _box(manual.box) if manual and manual.box else None
            base = Image.fromarray(frame).resize(size, Image.Resampling.BILINEAR)
            time_sec = point.source_time_sec
            header = (
                f"{segment_id}  source {time_sec:8.3f} s  "
                f"local {time_sec - start_sec:7.3f} s   (white: manual box)"
            )
            writer.write(_overlay(base, scale, record, manual_box, trail, header))
    finally:
        writer.close()


def _cell(value: Any) -> str:
    return "–" if value is None else str(value)


def _render_report(payload: dict[str, Any]) -> str:
    s, loo = payload["summary"], payload["leave_one_out"]
    manual = s["manual_coverage_seconds"]
    by = s["seconds_by_status"]
    seg = payload["segment"]
    lines = [
        f"# Hoop propagation — {seg['id']}",
        "",
        f"Generated {payload['created_at']} with `{payload['config_path']}`. "
        f"Segment {seg['start_sec']:.3f}–{seg['end_sec']:.3f} s, "
        f"{s['frames']} native frames. Seconds are sums of frame durations.",
        "",
        "## Coverage",
        "",
        "| | Manual intervals (TASK 010) | After propagation |",
        "|---|---:|---:|",
        f"| Hoop box | {manual['visible']:.2f} s | {s['box_seconds']:.2f} s "
        f"(keyframes {by.get('annotated', 0):.2f} s + propagated "
        f"{by.get('propagated', 0):.2f} s) |",
        f"| Not visible | {manual['not_visible']:.2f} s | "
        f"{by.get('not_visible', 0):.2f} s |",
        f"| Unknown | {manual['unknown']:.2f} s | {by.get('unknown', 0):.2f} s |",
        "",
        f"- Newly boxed where the manual ROIs were unknown: "
        f"{s['newly_boxed_seconds']:.2f} s.",
        f"- Inside manual *visible* intervals but now unknown (the constant "
        f"manual box was not confirmed by matching): "
        f"{s['manual_visible_now_unknown_seconds']:.2f} s.",
        f"- Reacquisitions after a lost pass: {s['reacquisitions']}.",
        "",
        "## Unknown frames by reason",
        "",
        "| Reason | Frames | Seconds |",
        "|---|---:|---:|",
    ]
    for reason, count in s["unknown_frames_by_reason"].items():
        lines.append(
            f"| {reason} | {count} | {s['unknown_seconds_by_reason'][reason]:.2f} |"
        )
    lines += [
        "",
        "## Scores and motion inside manual intervals",
        "",
        "| Quantity | min | p05 | median | p95 | max |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, key in (
        ("Running-template score (propagated)", "propagated_score"),
        ("Keyframe-template score (propagated)", "propagated_anchor_score"),
        ("Offset from the manual box, px", "offset_from_manual_box_px"),
    ):
        st = s[key]
        if st is None:
            lines.append(f"| {label} | – | – | – | – | – |")
        else:
            lines.append(
                f"| {label} | {st['min']} | {st['p05']} | {st['median']} | "
                f"{st['p95']} | {st['max']} |"
            )
    lines += [
        "",
        "The offset measures how far the camera moved the hoop away from the "
        "constant manual box inside its interval (the TASK 010 limitation); it is "
        "not an error of the tracker.",
        "",
        "## Unknown spans",
        "",
        "| From (s) | To (s) | Frames | Reasons |",
        "|---:|---:|---:|---|",
    ]
    for span in s["unknown_spans"]:
        reasons = ", ".join(f"{k} {v}" for k, v in span["reasons"].items())
        lines.append(
            f"| {span['start_sec']:.3f} | {span['end_sec']:.3f} | "
            f"{span['frames']} | {reasons} |"
        )
    lines += [
        "",
        "## Leave-one-out keyframe check",
        "",
        "Each keyframe is hidden in turn and its frame is propagated from the "
        "neighbouring keyframes. The keyframe boxes are Claude's draft accepted "
        "by the user, not independent ground truth, so this is an agreement "
        "check, not an accuracy metric.",
        "",
        f"Keyframes: {loo['keyframes']}; given a box when hidden: "
        f"{loo['with_box']}; centre error median "
        f"{loo['centre_error_px_median']} px, max {loo['centre_error_px_max']} px.",
        "",
        "| Keyframe | Time (s) | Hidden → | From | Centre error (px) | IoU |",
        "|---|---:|---|---|---:|---:|",
    ]
    for row in loo["rows"]:
        status = row["status"] + (f" ({row['reason']})" if row["reason"] else "")
        lines.append(
            f"| {row['entry_id']} | {row['source_time_sec']:.3f} | {status} | "
            f"{row['from_anchor'] or '–'} | "
            f"{_cell(row['centre_error_px'])} | {_cell(row['iou'])} |"
        )
    return "\n".join(lines) + "\n"


def run_hoop_track(
    rois_path: str | Path,
    segments_path: str | Path,
    segment_id: str,
    output_directory: str | Path,
    *,
    config_path: str | Path,
    write_video: bool = True,
    progress: Callable[[str], None] | None = None,
) -> Path:
    destination = Path(output_directory)
    if destination.exists():
        raise HoopTrackError(
            f"Output already exists; refusing to overwrite: '{destination}'."
        )
    config = load_hoop_tracking_config(config_path)
    rois_file = Path(rois_path)
    try:
        manifest = HoopRoiManifest.model_validate_json(
            rois_file.read_text(encoding="utf-8")
        )
    except (OSError, ValidationError) as exc:
        raise HoopTrackError(f"Unable to load hoop ROIs: {exc}") from exc
    selection = load_manifest(segments_path, manifest.source_video)
    segment = next((s for s in selection.segments if s.id == segment_id), None)
    if segment is None:
        raise HoopTrackError(f"Segment '{segment_id}' is not in the selection.")
    source_path = Path(manifest.source_video.path)
    report = inspect_video(source_path)
    if report["source_video"]["id"] != manifest.source_video.id:
        raise HoopTrackError("The video file does not match the hoop ROIs.")
    roi = config.content_roi
    if roi.x2 > manifest.frame_width_px or roi.y2 > manifest.frame_height_px:
        raise HoopTrackError("content_roi exceeds the frame.")

    _, _, timeline = read_frame_timeline(source_path, ffprobe_executable="ffprobe")
    points = [
        p for p in timeline if segment.start_sec <= p.source_time_sec <= segment.end_sec
    ]
    if len(points) < 2:
        raise HoopTrackError("The segment contains fewer than two frames.")
    if progress:
        progress(f"decoding {len(points)} frames")
    refs: list[FrameRef] = []
    frames: list[np.ndarray] = []
    for point, rgb in iter_frames(
        source_path,
        points,
        width_px=manifest.frame_width_px,
        height_px=manifest.frame_height_px,
    ):
        refs.append(FrameRef(point.decode_index, point.source_time_sec))
        frames.append(prepare_frame(rgb, config))
    if progress:
        progress("propagating")
    records = track_hoop(refs, frames, manifest, config)
    if progress:
        progress("leave-one-out check")
    loo = leave_one_out(refs, frames, manifest, config, records)
    del frames

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config_path": str(config_path),
        "config": config.model_dump(mode="json"),
        "inputs": {
            "source_video": manifest.source_video.model_dump(mode="json"),
            "hoop_rois_path": str(rois_file),
            "hoop_rois_sha256": sha256_file(rois_file),
        },
        "segment": {
            "id": segment.id,
            "start_sec": segment.start_sec,
            "end_sec": segment.end_sec,
        },
        "summary": summarize(records, manifest, segment.start_sec, segment.end_sec),
        "leave_one_out": loo,
        "frames": [r.model_dump(mode="json") for r in records],
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    try:
        atomic_write_text(
            staging / "hoop_track.json", json.dumps(payload, indent=2) + "\n"
        )
        atomic_write_text(staging / "report.md", _render_report(payload))
        render_timeline(
            records,
            segment.start_sec,
            segment.end_sec,
            config,
            staging / "timeline.png",
        )
        if write_video:
            if progress:
                progress("rendering overlay video")
            _render_video(
                source_path,
                points,
                records,
                manifest,
                segment.id,
                segment.start_sec,
                config.overlay_video_width_px,
                staging / "hoop_track.mp4",
            )
        os.replace(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination
