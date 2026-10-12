"""Overlay video to check manually initialized hoop ROIs over a segment."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from basketvision.annotation.hoop import (
    HoopRoiEntry,
    HoopRoiManifest,
    HoopRoiStorageError,
    HoopStatus,
)
from basketvision.annotation.schema import SegmentManifest
from basketvision.video.decode import iter_frames
from basketvision.video.metadata import inspect_video
from basketvision.video.overlay import OverlayWriter, even_size
from basketvision.video.sampling import read_frame_timeline

_VISIBLE = (40, 220, 90)
_NOT_VISIBLE = (230, 200, 40)
_UNKNOWN = (230, 60, 60)


def _draw(
    base: Image.Image,
    scale: float,
    entry: HoopRoiEntry | None,
    header: str,
    is_keyframe: bool,
) -> Image.Image:
    canvas = base.copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    if entry is None:
        status_text, colour = "hoop UNKNOWN (no ROI interval)", _UNKNOWN
    elif entry.status is HoopStatus.NOT_VISIBLE:
        status_text, colour = f"{entry.id}: hoop not visible", _NOT_VISIBLE
    else:
        assert entry.box is not None and entry.side is not None
        status_text, colour = f"{entry.id}: {entry.side.value} hoop", _VISIBLE
        box = tuple(
            round(v * scale)
            for v in (entry.box.x1, entry.box.y1, entry.box.x2, entry.box.y2)
        )
        draw.rectangle(box, outline=colour, width=4 if is_keyframe else 2)
    if is_keyframe:
        status_text += "  [KEYFRAME]"
    draw.rectangle((0, 0, canvas.width, 48), fill=(0, 0, 0))
    draw.text((6, 3), header, fill="white", font=font)
    draw.text((6, 26), status_text, fill=colour, font=font)
    return canvas


def render_hoop_check(
    manifest: HoopRoiManifest,
    selection: SegmentManifest,
    segment_id: str,
    output_path: str | Path,
    *,
    width_px: int = 1280,
) -> Path:
    """Write an MP4 of every native frame of a segment with its hoop ROI state."""
    destination = Path(output_path)
    if destination.exists():
        raise HoopRoiStorageError(
            f"Output already exists; refusing to overwrite: '{destination}'."
        )
    segment = next((s for s in selection.segments if s.id == segment_id), None)
    if segment is None:
        raise HoopRoiStorageError(f"Segment '{segment_id}' is not in the selection.")
    source_path = Path(manifest.source_video.path)
    report = inspect_video(source_path)
    if report["source_video"]["id"] != manifest.source_video.id:
        raise HoopRoiStorageError("The video file does not match the hoop ROIs.")

    _, _, points = read_frame_timeline(source_path, ffprobe_executable="ffprobe")
    selected = [
        p for p in points if segment.start_sec <= p.source_time_sec <= segment.end_sec
    ]
    if len(selected) < 2:
        raise HoopRoiStorageError("The segment contains fewer than two frames.")
    fps = (len(selected) - 1) / (
        selected[-1].source_time_sec - selected[0].source_time_sec
    )
    scale = width_px / manifest.frame_width_px
    size = (even_size(width_px), even_size(manifest.frame_height_px * scale))
    scale = size[0] / manifest.frame_width_px
    # Mark the frame nearest to each keyframe inside this segment.
    keyframe_indices = {
        min(
            selected, key=lambda p: abs(p.source_time_sec - entry.keyframe_sec)
        ).decode_index
        for entry in manifest.entries
        if segment.start_sec <= entry.keyframe_sec <= segment.end_sec
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix=f".{destination.stem}-", suffix=".mp4", dir=destination.parent
    )
    os.close(handle)
    temporary_path = Path(temporary)
    writer = OverlayWriter(temporary_path, *size, fps)
    try:
        try:
            for point, frame in iter_frames(
                source_path,
                selected,
                width_px=manifest.frame_width_px,
                height_px=manifest.frame_height_px,
            ):
                time_sec = point.source_time_sec
                base = Image.fromarray(frame).resize(size, Image.Resampling.BILINEAR)
                header = (
                    f"{segment_id}  source {time_sec:8.3f} s  "
                    f"local {time_sec - segment.start_sec:7.3f} s"
                )
                is_keyframe = point.decode_index in keyframe_indices
                writer.write(
                    _draw(base, scale, manifest.entry_at(time_sec), header, is_keyframe)
                )
        finally:
            writer.close()
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    return destination
