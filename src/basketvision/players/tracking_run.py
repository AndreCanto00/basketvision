"""Run player tracking on the shot windows of a probe (TASK 026).

Reads the detections of every frame of the 9 shot windows from a TASK 024
``player_probe.json`` (no new model run), estimates the camera shift per
frame, tracks each window with ByteTrack and writes ``player_tracks.json``,
``report.md`` and one overlay video ``player_tracks.mp4`` with the windows
one after the other, for visual verification.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from basketvision.annotation.schema import SourceVideo
from basketvision.annotation.teams import load_team_crops
from basketvision.errors import BasketVisionError
from basketvision.players.appearance import torso_histogram
from basketvision.players.probe import ALL_FRAMES, SHOT_WINDOWS
from basketvision.players.tracking import (
    PlayerTrackingConfig,
    WindowFrame,
    crop_label_check,
    cumulative_offsets,
    load_player_tracking_config,
    summarize_window,
    suppress_duplicates,
    track_record,
    track_window,
)
from basketvision.tracking.camera_motion import CameraMotionEstimator
from basketvision.utils.files import sha256_file
from basketvision.video.decode import iter_frames
from basketvision.video.metadata import inspect_video
from basketvision.video.overlay import OverlayWriter, even_size
from basketvision.video.sampling import read_frame_timeline

WHOLE_VIDEO_WINDOW = "whole_video"
DISCLAIMER = (
    "Label-free: track counts, lengths, gaps and overlaps describe the tracker's "
    "output; no identity is verified against annotations. The overlay video is "
    "the evidence for the visual check."
)
PALETTE = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
    (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212),
    (0, 128, 128), (220, 190, 255), (170, 110, 40), (255, 250, 200), (128, 0, 0),
    (170, 255, 195), (128, 128, 0), (255, 215, 180), (0, 0, 128), (255, 255, 255),
]  # fmt: skip


class PlayerTrackingError(BasketVisionError):
    """Raised when player tracking cannot run."""


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def _render_report(payload: dict[str, Any]) -> str:
    def q(values: dict[str, float] | None, digits: int = 1) -> str:
        if values is None:
            return "–"
        return " / ".join(
            f"{values[k]:.{digits}f}" for k in ("min", "p10", "p50", "p90", "max")
        )

    total = payload["summary"]
    lines = [
        "# Player tracking (TASK 026)",
        "",
        f"> {DISCLAIMER}",
        "",
        f"- Tracker: {payload['tracker']['name']}"
        + (f" {payload['tracker']['version']}" if payload["tracker"]["version"] else "")
        + f", {payload['tracker']['parameters']}",
        f"- Detections: `{payload['inputs']['probe_path']}` (TASK 024 probe), "
        f"classes {', '.join(payload['config']['detections']['classes'])}",
        f"- Windows: {len(payload['windows'])}, frames {total['frames']}, tracks "
        f"{total['tracks']} ({total['player_tracks']} player, "
        f"{total['referee_tracks']} referee by majority vote)",
        f"- Confident boxes (≥ activation threshold) in a track: "
        f"{total['confident_boxes_in_tracks']} of {total['confident_boxes']}",
        f"- Wall time {payload['wall_sec']:.0f} s",
        "",
        "Quantiles are min / p10 / p50 / p90 / max. *Starts/ends inside* count "
        "tracks that begin or stop more than the edge margin away from the "
        "window edges (fragmentation or people entering/leaving the picture).",
        "",
        "| Event | Window (s) | Frames | Tracks (player/ref) | Short | Whole window "
        "| Starts inside | Ends inside | Mixed class | Tracks per frame "
        "| Duration s | Duplicate frames | Possible ID switch | Camera unreliable |",
        "|" + "---|" * 14,
    ]
    for w in payload["windows"]:
        lines.append(
            f"| {w['event_id']} | {w['start_sec']:.1f}–{w['end_sec']:.1f} "
            f"| {w['frames']} | {w['tracks']} ({w['player_tracks']}/"
            f"{w['referee_tracks']}) | {w['short_tracks']} "
            f"| {w['tracks_covering_whole_window']} | {w['starts_inside_window']} "
            f"| {w['ends_inside_window']} | {w['mixed_class_tracks']} "
            f"| {q(w['tracks_per_frame'], 0)} | {q(w['track_duration_sec'])} "
            f"| {w['duplicate_frames']} "
            f"| {', '.join(map(str, w['possible_id_switches'])) or '–'} "
            f"| {w['camera_unreliable_frames']} |"
        )
    lines += [
        "",
        "*Possible ID switch*: tracks whose camera-compensated centre jumps more "
        f"than {payload['config']['analysis']['jump_flag_box_heights']} box "
        "heights between consecutive observations (see `max_jump_sec`).",
        "",
        _crop_check_lines(payload.get("crop_label_check")),
        "`player_tracks.mp4`: the 9 windows in order; coloured boxes are tracked "
        "detections with their track ID (R = referee majority), thin grey boxes "
        "are detections ≥ the activation threshold left outside every track.",
        "",
    ]
    return "\n".join(lines)


def _crop_check_lines(check: dict[str, Any] | None) -> str:
    if check is None:
        return "No crop-label check (no `--crop-labels`).\n"
    conflicts = ", ".join(map(str, check["tracks_with_both_teams"])) or "none"
    return (
        "**Check against the human crop labels (TASK 025):** "
        f"{check['crops_matched_to_a_track']} of {check['crops']} reviewed crops "
        "in the windows fall on a track point; "
        f"{check['tracks_with_two_or_more_team_crops']} tracks hold 2+ team crops; "
        f"tracks holding both teams (certain cross-team switch): {conflicts}. "
        "Same-team switches are not visible to this check.\n"
    )


def run_player_tracking(
    config_path: str | Path,
    probe_path: str | Path,
    source_path: str | Path,
    output_directory: str | Path,
    *,
    video: bool = True,
    crop_labels: str | Path | None = None,
    whole_video: bool = False,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Track the shot windows, or (``whole_video``) every frame of a probe
    run with ``all_frames`` as one window named ``whole_video``."""
    destination = Path(output_directory)
    if destination.exists():
        raise PlayerTrackingError(
            f"Output already exists; refusing to overwrite: '{destination}'."
        )
    config: PlayerTrackingConfig = load_player_tracking_config(config_path)
    probe_file = Path(probe_path)
    probe = json.loads(probe_file.read_text(encoding="utf-8"))
    source = Path(source_path)
    report = inspect_video(source)
    info = report["source_video"]
    if probe["inputs"]["source_video"]["id"] != info["id"]:
        raise PlayerTrackingError("The probe belongs to a different source video.")
    width = int(report["probe"]["video_stream"]["width_px"])
    height = int(report["probe"]["video_stream"]["height_px"])
    roi = config.camera.content_roi
    if roi.x2 > width or roi.y2 > height:
        raise PlayerTrackingError(f"content_roi exceeds the {width}x{height} frame.")

    started = time.perf_counter()
    wanted_set = ALL_FRAMES if whole_video else SHOT_WINDOWS
    records = sorted(
        (
            # The whole video is one window; records are copied so the probe
            # payload keeps its own shot_event_id.
            r | {"shot_event_id": WHOLE_VIDEO_WINDOW} if whole_video else r
            for r in probe["frame_records"]
            if wanted_set in r["sets"]
        ),
        key=lambda r: r["source_time_sec"],
    )
    by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_event[record["shot_event_id"]].append(record)
    windows = (
        [{"event_id": WHOLE_VIDEO_WINDOW, "label": "all"}]
        if whole_video and records
        else [w for w in probe["shot_windows"] if w["event_id"] in by_event]
    )
    if not windows:
        raise PlayerTrackingError(f"The probe has no {wanted_set} frames.")

    _, _, timeline = read_frame_timeline(source, ffprobe_executable="ffprobe")
    by_index = {p.decode_index: p for p in timeline}
    by_record = {r["decode_index"]: r for r in records}
    points = [by_index[r["decode_index"]] for r in records]

    # Pass 1: camera shift per frame, restarting at each window.
    shifts: dict[int, tuple[tuple[float, float] | None, float | None]] = {}
    estimators: dict[str, CameraMotionEstimator] = {}
    event_of = {r["decode_index"]: r["shot_event_id"] for r in records}
    detections_of: dict[int, list[dict[str, Any]]] = {}
    appearance = config.appearance
    for point, frame in iter_frames(source, points, width_px=width, height_px=height):
        detections = [dict(d) for d in by_record[point.decode_index]["detections"]]
        if config.method == "appearance":
            for detection in detections:
                if detection["class_name"] in config.detections.classes:
                    detection["appearance"] = torso_histogram(
                        frame, detection["bbox_xyxy"], appearance.torso, appearance.bins
                    )
        detections_of[point.decode_index] = detections
        event_id = event_of[point.decode_index]
        estimator = estimators.setdefault(
            event_id, CameraMotionEstimator(roi, config.camera.downscale)
        )
        shift = estimator.update(frame)
        shifts[point.decode_index] = (
            (None, None)
            if shift is None
            else ((shift.dx_px, shift.dy_px), shift.response)
        )
    if progress is not None:
        progress("camera motion done")

    window_rows: list[dict[str, Any]] = []
    all_tracks: list[dict[str, Any]] = []
    offsets_by_index: dict[int, tuple[float, float]] = {}
    next_id = 1
    for window in windows:
        rows = by_event[window["event_id"]]
        offsets, reliable = cumulative_offsets(
            [shifts[r["decode_index"]] for r in rows], config.camera
        )
        frames = [
            WindowFrame(
                decode_index=r["decode_index"],
                source_time_sec=r["source_time_sec"],
                detections=detections_of[r["decode_index"]],
                camera_offset_px=offset,
            )
            for r, offset in zip(rows, offsets, strict=True)
        ]
        offsets_by_index |= {f.decode_index: f.camera_offset_px for f in frames}
        positions = {f.decode_index: i for i, f in enumerate(frames)}
        window_offsets = {f.decode_index: f.camera_offset_px for f in frames}
        tracks = []
        for raw in track_window(frames, window["event_id"], config):
            raw.track_id, next_id = next_id, next_id + 1
            tracks.append(track_record(raw, positions, window_offsets))
        all_tracks += tracks
        summary_window = {
            "event_id": window["event_id"],
            "label": window["label"],
            "start_sec": frames[0].source_time_sec,
            "end_sec": frames[-1].source_time_sec,
        }
        window_rows.append(
            summarize_window(summary_window, frames, tracks, reliable, config)
        )

    crop_check = None
    if crop_labels is not None:
        labels_file = Path(crop_labels)
        manifest = load_team_crops(
            labels_file,
            SourceVideo(
                id=info["id"], path=info["path"], duration_sec=info["duration_sec"]
            ),
        )
        reviewed = [
            {"decode_index": c.decode_index, "box_xyxy": c.box_xyxy, "label": c.label}
            for c in manifest.crops
            if c.reviewed and c.decode_index in event_of
        ]
        crop_check = {
            "path": labels_file.as_posix(),
            "sha256": sha256_file(labels_file),
            "complete": manifest.is_complete,
            **crop_label_check(all_tracks, reviewed, {"team_a", "team_b"}),
        }

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    try:
        if video:
            _write_overlay(
                staging / "player_tracks.mp4",
                source,
                points,
                records,
                all_tracks,
                window_rows,
                event_of,
                config,
                width,
                height,
            )
        payload = _payload(
            config,
            config_path,
            probe,
            probe_file,
            info,
            width,
            height,
            window_rows,
            all_tracks,
            offsets_by_index,
            time.perf_counter() - started,
        )
        payload["crop_label_check"] = crop_check
        (staging / "player_tracks.json").write_text(
            json.dumps(payload, indent=1) + "\n", encoding="utf-8"
        )
        (staging / "report.md").write_text(_render_report(payload), encoding="utf-8")
        os.replace(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination / "player_tracks.json"


def _write_overlay(
    video_path: Path,
    source: Path,
    points: list[Any],
    records: list[dict[str, Any]],
    all_tracks: list[dict[str, Any]],
    window_rows: list[dict[str, Any]],
    event_of: dict[int, str],
    config: PlayerTrackingConfig,
    width: int,
    height: int,
) -> None:
    """One MP4 with the windows one after the other."""
    roi = config.camera.content_roi
    scale = config.overlay.width_px / (roi.x2 - roi.x1)
    out_w = even_size(config.overlay.width_px)
    out_h = even_size((roi.y2 - roi.y1) * scale)
    by_frame: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for track in all_tracks:
        for point in track["points"]:
            by_frame[point["decode_index"]].append((track, point))
    record_by_index = {r["decode_index"]: r for r in records}
    label_of = {w["event_id"]: w["label"] for w in window_rows}
    font, small = _font(22), _font(15)
    threshold = config.activation_threshold

    def to_view(box: list[int]) -> list[float]:
        return [
            (box[0] - roi.x1) * scale,
            (box[1] - roi.y1) * scale,
            (box[2] - roi.x1) * scale,
            (box[3] - roi.y1) * scale,
        ]

    writer = OverlayWriter(video_path, out_w, out_h, 30.0)
    try:
        for point, frame in iter_frames(
            source, points, width_px=width, height_px=height
        ):
            image = Image.fromarray(frame[roi.y1 : roi.y2, roi.x1 : roi.x2])
            image = image.resize((out_w, out_h))
            draw = ImageDraw.Draw(image)
            tracked = by_frame.get(point.decode_index, [])
            detections = suppress_duplicates(
                [
                    d
                    for d in record_by_index[point.decode_index]["detections"]
                    if d["class_name"] in config.detections.classes
                    and d["detection_confidence"] >= threshold
                ],
                config.detections.nms_iou,
            )
            tracked_boxes = {tuple(p["box"]) for _, p in tracked}
            for detection in detections:
                if tuple(detection["bbox_xyxy"]) not in tracked_boxes:
                    draw.rectangle(
                        to_view(detection["bbox_xyxy"]), outline=(150, 150, 150)
                    )
            for track, p in tracked:
                color = PALETTE[track["track_id"] % len(PALETTE)]
                view = to_view(p["box"])
                draw.rectangle(view, outline=color, width=3)
                tag = str(track["track_id"])
                if track["majority_class"] == "referee":
                    tag += " R"
                draw.rectangle(
                    (view[0], view[1] - 18, view[0] + 9 * len(tag) + 6, view[1]),
                    fill=color,
                )
                draw.text((view[0] + 3, view[1] - 18), tag, fill=(0, 0, 0), font=small)
            event_id = event_of[point.decode_index]
            draw.rectangle((0, 0, out_w, 32), fill=(0, 0, 0))
            draw.text(
                (8, 4),
                f"{event_id} ({label_of[event_id]})  t={point.source_time_sec:.2f}s"
                f"  tracks in frame: {len(tracked)}",
                fill=(255, 255, 0),
                font=font,
            )
            writer.write(image)
    finally:
        writer.close()


def _payload(
    config: PlayerTrackingConfig,
    config_path: str | Path,
    probe: dict[str, Any],
    probe_file: Path,
    info: dict[str, Any],
    width: int,
    height: int,
    window_rows: list[dict[str, Any]],
    all_tracks: list[dict[str, Any]],
    offsets_by_index: dict[int, tuple[float, float]],
    wall_sec: float,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "disclaimer": DISCLAIMER,
        "config_path": Path(config_path).as_posix(),
        "config": config.model_dump(mode="json"),
        "tracker": (
            {
                "name": "basketvision appearance tracker (D037)",
                "version": None,
                "parameters": config.appearance.model_dump(mode="json"),
            }
            if config.method == "appearance"
            else {
                "name": "trackers.ByteTrackTracker",
                "version": version("trackers"),
                "parameters": config.bytetrack.model_dump(),
            }
        ),
        "inputs": {
            "source_video": {
                **info,
                "frame_width_px": width,
                "frame_height_px": height,
            },
            "probe_path": probe_file.as_posix(),
            "probe_sha256": sha256_file(probe_file),
        },
        "model": probe["model"],
        "bbox_convention": "pixel xyxy, top-left origin, source frame size",
        "camera_motion": {
            "method": "cv2.phaseCorrelate on the grayscale content picture, "
            "restarted at each window",
            "convention": "compensated = image coordinates - cumulative offset",
        },
        "windows": window_rows,
        "summary": {
            key: sum(w[key] for w in window_rows)
            for key in (
                "frames",
                "tracks",
                "player_tracks",
                "referee_tracks",
                "short_tracks",
                "starts_inside_window",
                "ends_inside_window",
                "duplicate_frames",
                "confident_boxes",
                "confident_boxes_in_tracks",
            )
        },
        "camera_offsets_px": {
            str(k): [round(v[0], 1), round(v[1], 1)]
            for k, v in sorted(offsets_by_index.items())
        },
        "tracks": all_tracks,
        "wall_sec": wall_sec,
    }
