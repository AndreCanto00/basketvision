"""Run the ball tracker on a TASK 012 segment detection pass.

Outputs, staged and moved into place at the end:

* ``ball_tracks.json`` — config, inputs (with SHA-256), tracks with their
  observed/interpolated points, the per-frame ball choice and a summary;
* ``report.md`` — label-free summary for review (no precision/recall);
* ``timeline.png`` — per-frame ball status, shot windows, competing tracks;
* ``ball_tracks.mp4`` — overlay of every native frame (optional).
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

from PIL import Image, ImageDraw, ImageFont
from pydantic import ValidationError

from basketvision.annotation.schema import GroundTruthManifest
from basketvision.errors import BasketVisionError
from basketvision.tracking.ball_config import (
    BallTrackerConfig,
    load_ball_tracking_config,
)
from basketvision.tracking.ball_tracker import FrameInput, track_balls
from basketvision.utils.files import atomic_write_text, sha256_file
from basketvision.video.decode import iter_frames
from basketvision.video.overlay import OverlayWriter, even_size
from basketvision.video.sampling import read_frame_timeline

_STATUS_COLOURS = {
    "observed": (40, 200, 90),
    "interpolated": (240, 190, 30),
    "missing": (220, 60, 60),
}
_CLASS_COLOURS = {
    "ball": (255, 140, 0),
    "static": (200, 60, 255),
    "noise": (170, 170, 170),
}
_INTERPOLATED_COLOUR = (255, 230, 0)
_TRAIL_POINTS = 15
_WINDOW_MARGIN_SEC = 1.0


class BallTrackError(BasketVisionError):
    """Raised when ball tracking cannot run on the given inputs."""


def _load_json(path: Path, what: str) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BallTrackError(f"Unable to read {what} '{path}': {exc}") from exc


def frame_inputs(
    detections: dict[str, Any], config: BallTrackerConfig
) -> list[FrameInput]:
    frames: list[FrameInput] = []
    for record in detections["frames"]:
        shift = record.get("camera_shift_px")
        frames.append(
            FrameInput(
                decode_index=record["decode_index"],
                time_sec=record["source_time_sec"],
                camera_shift_px=None if shift is None else (shift[0], shift[1]),
                camera_response=record.get("camera_response"),
                balls=tuple(
                    (tuple(d["bbox_xyxy"]), d["detection_confidence"])
                    for d in record["detections"]
                    if d["class_name"] == config.ball_class
                ),
            )
        )
    return frames


def _durations(times: list[float], end_sec: float) -> list[float]:
    return [b - a for a, b in pairwise(times)] + [max(0.0, end_sec - times[-1])]


def _runs(
    records: list[dict[str, Any]], durations: list[float], status: str
) -> list[tuple[float, float]]:
    runs: list[tuple[float, float]] = []
    start: float | None = None
    end = 0.0
    for record, duration in zip(records, durations, strict=True):
        if record["status"] == status:
            if start is None:
                start = record["source_time_sec"]
            end = record["source_time_sec"] + duration
        elif start is not None:
            runs.append((start, end))
            start = None
    if start is not None:
        runs.append((start, end))
    return runs


def shot_windows(
    ground_truth: GroundTruthManifest | None, segment_id: str
) -> list[dict[str, Any]]:
    """[release − 1 s, rim crossing or anchor + 1 s] for each annotated shot."""
    if ground_truth is None:
        return []
    windows = []
    for event in ground_truth.annotations:
        if event.segment_id != segment_id or event.shot_release_sec is None:
            continue
        end = event.rim_crossing_sec or event.anchor_sec or event.shot_release_sec
        windows.append(
            {
                "event_id": event.event_id,
                "label": event.label.value
                if hasattr(event.label, "value")
                else str(event.label),
                "start_sec": event.shot_release_sec - _WINDOW_MARGIN_SEC,
                "end_sec": end + _WINDOW_MARGIN_SEC,
            }
        )
    return windows


def summarize(
    result: dict[str, Any],
    start_sec: float,
    end_sec: float,
    windows: list[dict[str, Any]],
) -> dict[str, Any]:
    records = result["frames"]
    times = [r["source_time_sec"] for r in records]
    durations = _durations(times, end_sec)
    seconds: Counter[str] = Counter()
    for record, duration in zip(records, durations, strict=True):
        seconds[record["status"]] += duration
    competing = sum(
        d for r, d in zip(records, durations, strict=True) if r["competing_tracks"] > 0
    )
    unreliable_camera = sum(1 for r in records if not r["camera_reliable"])
    classes = Counter(t["class"] for t in result["tracks"])
    ball_tracks = [t for t in result["tracks"] if t["class"] == "ball"]
    missing_runs = sorted(
        _runs(records, durations, "missing"), key=lambda r: r[0] - r[1]
    )

    window_rows = []
    for window in windows:
        inside = [
            (r, d)
            for r, d in zip(records, durations, strict=True)
            if window["start_sec"] <= r["source_time_sec"] < window["end_sec"]
        ]
        by: Counter[str] = Counter()
        for record, duration in inside:
            by[record["status"]] += duration
        sub_records = [r for r, _ in inside]
        sub_durations = [d for _, d in inside]
        longest = max(
            (b - a for a, b in _runs(sub_records, sub_durations, "missing")),
            default=0.0,
        )
        window_rows.append(
            {
                **{k: window[k] for k in ("event_id", "label")},
                "start_sec": round(window["start_sec"], 3),
                "end_sec": round(window["end_sec"], 3),
                "seconds_by_status": {k: round(v, 3) for k, v in by.items()},
                "longest_missing_sec": round(longest, 3),
                "tracks": sorted({r["track_id"] for r in sub_records if r["track_id"]}),
            }
        )

    return {
        "frames": len(records),
        "segment_seconds": round(end_sec - start_sec, 3),
        "seconds_by_status": {k: round(v, 3) for k, v in seconds.items()},
        "competing_tracks_seconds": round(competing, 3),
        "camera_unreliable_frames": unreliable_camera,
        "tracks_by_class": dict(classes),
        "ball_track_observations": sorted(
            (t["observations"] for t in ball_tracks), reverse=True
        ),
        "ball_track_duration_sec_median": round(
            statistics.median(t["end_sec"] - t["start_sec"] for t in ball_tracks), 3
        )
        if ball_tracks
        else None,
        "rejected_jumps": sum(t["rejected_jumps"] for t in result["tracks"]),
        "static_tracks": [
            {
                "track_id": t["track_id"],
                "start_sec": t["start_sec"],
                "end_sec": t["end_sec"],
                "observations": t["observations"],
                "confidence_mean": t["confidence_mean"],
                "p90_speed_px_per_sec": t["p90_speed_px_per_sec"],
                "first_box": t["points"][0]["box"],
            }
            for t in result["tracks"]
            if t["class"] == "static"
        ],
        "longest_missing_spans": [
            {"start_sec": round(a, 3), "end_sec": round(b, 3)}
            for a, b in missing_runs[:10]
        ],
        "shot_windows": window_rows,
    }


# --- drawing -----------------------------------------------------------------


def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def render_timeline(
    result: dict[str, Any],
    start_sec: float,
    end_sec: float,
    windows: list[dict[str, Any]],
    path: Path,
    *,
    width_px: int = 1600,
) -> None:
    height, left = 260, 50
    image = Image.new("RGB", (width_px, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    font = _font(13)
    span = max(end_sec - start_sec, 1e-9)

    def x_of(t: float) -> float:
        return left + (t - start_sec) / span * (width_px - left - 10)

    records = result["frames"]
    times = [r["source_time_sec"] for r in records] + [end_sec]
    for window in windows:
        draw.rectangle(
            (x_of(window["start_sec"]), 30, x_of(window["end_sec"]), 230),
            fill=(225, 235, 255),
        )
        draw.text(
            (x_of(window["start_sec"]) + 2, 214),
            f"{window['event_id']} {window['label']}",
            fill=(40, 60, 160),
            font=font,
        )
    for record, t0, t1 in zip(records, times, times[1:], strict=False):
        colour = _STATUS_COLOURS[record["status"]]
        draw.rectangle((x_of(t0), 40, x_of(t1), 80), fill=colour)
        if record["competing_tracks"]:
            draw.rectangle((x_of(t0), 86, x_of(t1), 96), fill=(120, 0, 160))
        if not record["camera_reliable"]:
            draw.rectangle((x_of(t0), 100, x_of(t1), 106), fill=(0, 0, 0))
        if record["confidence"] is not None:
            y = 200 - record["confidence"] * 80
            draw.point((x_of(t0), y), fill=(30, 90, 200))
    for value in (0.3, 0.5, 1.0):
        y = 200 - value * 80
        draw.line((left, y, width_px - 10, y), fill=(215, 215, 215))
        draw.text((4, y - 7), f"{value:.1f}", fill=(120, 120, 120), font=font)
    for second in range(int(start_sec) + 1, int(end_sec) + 1, 5):
        x = x_of(second)
        draw.line((x, 80, x, 84), fill=(0, 0, 0))
        draw.text((x - 8, 240), f"{second}s", fill=(0, 0, 0), font=font)
    draw.text(
        (left, 8),
        "ball: green observed | yellow interpolated | red missing — purple: competing "
        "tracks | black: camera shift unreliable | blue dots: confidence — "
        "shaded: shot windows",
        fill=(0, 0, 0),
        font=font,
    )
    image.save(path)


def _render_video(
    source_path: Path,
    detections: dict[str, Any],
    result: dict[str, Any],
    segment_id: str,
    start_sec: float,
    width_px: int,
    path: Path,
) -> None:
    info = detections["input"]["source_video"]
    frame_w, frame_h = info["frame_width_px"], info["frame_height_px"]
    scale = width_px / frame_w
    size = (even_size(width_px), even_size(frame_h * scale))
    scale = size[0] / frame_w
    _, _, timeline = read_frame_timeline(source_path, ffprobe_executable="ffprobe")
    by_index = {p.decode_index: p for p in timeline}
    points = [by_index[r["decode_index"]] for r in result["frames"]]
    fps = (len(points) - 1) / (points[-1].source_time_sec - points[0].source_time_sec)
    at_position: list[list[tuple[dict[str, Any], dict[str, Any]]]] = [
        [] for _ in points
    ]
    for track in result["tracks"]:
        for point in track["points"]:
            at_position[point["position"]].append((track, point))
    chosen_trail: list[tuple[float, float]] = []
    previous_track: int | None = None
    font = _font(15)
    writer = OverlayWriter(path, *size, fps)
    try:
        for position, (point, frame) in enumerate(
            iter_frames(source_path, points, width_px=frame_w, height_px=frame_h)
        ):
            record = result["frames"][position]
            image = Image.fromarray(frame).resize(size, Image.Resampling.BILINEAR)
            draw = ImageDraw.Draw(image)
            for track, track_point in at_position[position]:
                box = [v * scale for v in track_point["box"]]
                chosen = track["track_id"] == record["track_id"]
                interpolated = track_point["status"] == "interpolated"
                colour = (
                    _INTERPOLATED_COLOUR
                    if interpolated
                    else _CLASS_COLOURS[track["class"]]
                )
                draw.rectangle(box, outline=colour, width=3 if chosen else 1)
                label = f"#{track['track_id']} {track['class']}"
                if track_point["confidence"] is not None:
                    label += f" {track_point['confidence']:.2f}"
                if interpolated:
                    label += " INTERP"
                draw.text((box[0], max(0, box[1] - 16)), label, fill=colour, font=font)
            if record["box"] is None or record["track_id"] != previous_track:
                chosen_trail = []
            if record["box"] is not None:
                b = record["box"]
                chosen_trail = [
                    *chosen_trail,
                    ((b[0] + b[2]) / 2 * scale, (b[1] + b[3]) / 2 * scale),
                ][-_TRAIL_POINTS:]
                if len(chosen_trail) > 1:
                    draw.line(chosen_trail, fill=(255, 140, 0), width=2)
            previous_track = record["track_id"]
            draw.rectangle((0, 0, size[0], 46), fill=(0, 0, 0))
            time_sec = point.source_time_sec
            draw.text(
                (6, 3),
                f"{segment_id}  source {time_sec:8.3f} s  local "
                f"{time_sec - start_sec:7.3f} s",
                fill="white",
                font=font,
            )
            status = record["status"].upper()
            if record["track_id"] is not None:
                status += f"  track #{record['track_id']}"
            if record["competing_tracks"]:
                status += f"  (+{record['competing_tracks']} competing)"
            if not record["camera_reliable"]:
                status += "  camera shift unreliable"
            draw.text(
                (6, 24), status, fill=_STATUS_COLOURS[record["status"]], font=font
            )
            writer.write(image)
    finally:
        writer.close()


def _render_report(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    seg = payload["segment"]
    by = s["seconds_by_status"]
    lines = [
        f"# Ball tracking — {seg['id']}",
        "",
        f"Generated {payload['created_at_utc']} from "
        f"`{payload['inputs']['detections_path']}` with `{payload['config_path']}`. "
        f"Segment {seg['start_sec']:.3f}–{seg['end_sec']:.3f} s, {s['frames']} "
        "native frames. Label-free: no precision or recall is claimed; seconds are "
        "sums of frame durations.",
        "",
        "## Per-frame ball",
        "",
        "| Status | Seconds | Share |",
        "|---|---:|---:|",
    ]
    for status in ("observed", "interpolated", "missing"):
        value = by.get(status, 0.0)
        lines.append(f"| {status} | {value:.2f} | {value / s['segment_seconds']:.0%} |")
    lines += [
        "",
        f"- Seconds with competing ball tracks (ambiguous choice): "
        f"{s['competing_tracks_seconds']:.2f}.",
        f"- Frames with an unreliable camera shift: {s['camera_unreliable_frames']}.",
        f"- Tracks by class: {s['tracks_by_class']}; rejected implausible jumps: "
        f"{s['rejected_jumps']}.",
        f"- Ball tracks, observations per track (largest first): "
        f"{s['ball_track_observations'][:15]}; median duration "
        f"{s['ball_track_duration_sec_median']} s.",
        "",
        "## Shot windows (ground truth release − 1 s to rim/anchor + 1 s)",
        "",
        "| Event | Window (s) | Observed | Interpolated | Missing | Longest gap |"
        " Tracks |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in s["shot_windows"]:
        w = row["seconds_by_status"]
        lines.append(
            f"| {row['event_id']} {row['label']} | {row['start_sec']:.2f}–"
            f"{row['end_sec']:.2f} | {w.get('observed', 0):.2f} s | "
            f"{w.get('interpolated', 0):.2f} s | {w.get('missing', 0):.2f} s | "
            f"{row['longest_missing_sec']:.2f} s | "
            f"{', '.join(f'#{t}' for t in row['tracks']) or '–'} |"
        )
    lines += [
        "",
        "## Static tracks (motionless: false positives, or a ball held still)",
        "",
        "| Track | From (s) | To (s) | Observations | Mean conf | p90 speed (px/s) |"
        " First box |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for t in s["static_tracks"]:
        lines.append(
            f"| #{t['track_id']} | {t['start_sec']:.3f} | {t['end_sec']:.3f} | "
            f"{t['observations']} | {t['confidence_mean']:.2f} | "
            f"{t['p90_speed_px_per_sec']} | {[round(v) for v in t['first_box']]} |"
        )
    lines += [
        "",
        "## Longest missing spans",
        "",
        "| From (s) | To (s) | Length (s) |",
        "|---:|---:|---:|",
    ]
    for span in s["longest_missing_spans"]:
        lines.append(
            f"| {span['start_sec']:.3f} | {span['end_sec']:.3f} | "
            f"{span['end_sec'] - span['start_sec']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def run_ball_track(
    detections_path: str | Path,
    output_directory: str | Path,
    *,
    config_path: str | Path,
    ground_truth_path: str | Path | None,
    write_video: bool = True,
    progress: Callable[[str], None] | None = None,
) -> Path:
    destination = Path(output_directory)
    if destination.exists():
        raise BallTrackError(
            f"Output already exists; refusing to overwrite: '{destination}'."
        )
    config = load_ball_tracking_config(config_path)
    detections_file = Path(detections_path)
    detections = _load_json(detections_file, "segment detections")
    segment = detections["segment"]
    ground_truth = None
    if ground_truth_path is not None and Path(ground_truth_path).exists():
        try:
            ground_truth = GroundTruthManifest.model_validate_json(
                Path(ground_truth_path).read_text(encoding="utf-8")
            )
        except (OSError, ValidationError) as exc:
            raise BallTrackError(f"Unable to load ground truth: {exc}") from exc
        if ground_truth.source_video.id != detections["input"]["source_video"]["id"]:
            raise BallTrackError("The ground truth belongs to a different video.")
    windows = shot_windows(ground_truth, segment["id"])

    frames = frame_inputs(detections, config.tracking)
    result = track_balls(frames, config.tracking)
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "config_path": str(config_path),
        "config": config.tracking.model_dump(mode="json"),
        "inputs": {
            "detections_path": detections_file.as_posix(),
            "detections_sha256": sha256_file(detections_file),
            "ground_truth_path": None
            if ground_truth is None
            else Path(ground_truth_path).as_posix(),  # type: ignore[arg-type]
            "source_video": detections["input"]["source_video"],
            "model": detections["model"],
        },
        "segment": segment,
        "summary": summarize(result, segment["start_sec"], segment["end_sec"], windows),
        **result,
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    try:
        atomic_write_text(staging / "ball_tracks.json", json.dumps(payload) + "\n")
        atomic_write_text(staging / "report.md", _render_report(payload))
        render_timeline(
            result,
            segment["start_sec"],
            segment["end_sec"],
            windows,
            staging / "timeline.png",
        )
        if write_video:
            if progress is not None:
                progress("rendering overlay video")
            _render_video(
                Path(detections["input"]["source_video"]["path"]),
                detections,
                result,
                segment["id"],
                segment["start_sec"],
                config.tracking.overlay_video_width_px,
                staging / "ball_tracks.mp4",
            )
        os.replace(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination
