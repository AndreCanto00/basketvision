"""PTS-aware frame sampling and labeled contact-sheet generation."""

from __future__ import annotations

import bisect
import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from basketvision.utils.parsing import optional_float, optional_int
from basketvision.utils.process import resolve_executable
from basketvision.video.metadata import VideoInspectionError, inspect_video


class FrameSamplingError(VideoInspectionError):
    """Raised when frames cannot be sampled with a reliable time mapping."""


@dataclass(frozen=True)
class FramePoint:
    """One decoded frame located on the source video timeline."""

    decode_index: int
    pts: int | None
    pts_time_sec: float
    source_time_sec: float


def read_frame_timeline(
    input_path: Path,
    *,
    ffprobe_executable: str,
) -> tuple[str, float, list[FramePoint]]:
    ffprobe = resolve_executable(ffprobe_executable, FrameSamplingError)
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_frames",
        "-show_streams",
        "-show_format",
        "-show_entries",
        (
            "frame=best_effort_timestamp,best_effort_timestamp_time:"
            "stream=time_base,start_time:format=start_time"
        ),
        "-of",
        "json",
        str(input_path),
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=600,
        )
    except subprocess.TimeoutExpired as exc:
        raise FrameSamplingError(
            f"ffprobe timed out while reading frame timestamps from '{input_path}'."
        ) from exc
    if completed.returncode != 0:
        detail = completed.stderr.strip() or "unknown ffprobe error"
        raise FrameSamplingError(f"Unable to read frame timestamps: {detail}")

    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise FrameSamplingError(
            "ffprobe returned invalid frame-timeline JSON."
        ) from exc

    streams = payload.get("streams", [])
    if not streams:
        raise FrameSamplingError("ffprobe returned no video stream timing.")
    stream = streams[0]
    time_base = stream.get("time_base")
    if not time_base:
        raise FrameSamplingError("The video stream has no time base.")

    format_data = payload.get("format", {})
    start_time_sec = optional_float(stream.get("start_time"))
    if start_time_sec is None:
        start_time_sec = optional_float(format_data.get("start_time"))

    raw_frames = payload.get("frames", [])
    timestamped: list[tuple[int, int | None, float]] = []
    for decode_index, frame in enumerate(raw_frames):
        pts_time_sec = optional_float(frame.get("best_effort_timestamp_time"))
        if pts_time_sec is None:
            continue
        timestamped.append(
            (
                decode_index,
                optional_int(frame.get("best_effort_timestamp")),
                pts_time_sec,
            )
        )
    if not timestamped:
        raise FrameSamplingError("No decoded frame has a usable PTS timestamp.")
    if start_time_sec is None:
        start_time_sec = timestamped[0][2]

    points: list[FramePoint] = []
    previous = -math.inf
    for decode_index, pts, pts_time_sec in timestamped:
        source_time_sec = pts_time_sec - start_time_sec
        if -1e-6 < source_time_sec < 0:
            source_time_sec = 0.0
        if source_time_sec < 0:
            continue
        if source_time_sec < previous:
            raise FrameSamplingError("Decoded frame timestamps are not monotonic.")
        previous = source_time_sec
        points.append(
            FramePoint(
                decode_index=decode_index,
                pts=pts,
                pts_time_sec=pts_time_sec,
                source_time_sec=source_time_sec,
            )
        )
    if not points:
        raise FrameSamplingError(
            "No non-negative source-relative frame timestamp exists."
        )
    return str(time_base), start_time_sec, points


def select_frame_points(
    points: list[FramePoint],
    *,
    duration_sec: float,
    every_sec: float,
) -> list[tuple[float, FramePoint]]:
    """Select the first observed frame at or after each regular target time."""
    if not math.isfinite(every_sec) or every_sec <= 0:
        raise FrameSamplingError(
            "--every-sec must be a finite number greater than zero."
        )
    if not points:
        raise FrameSamplingError("Cannot sample an empty frame timeline.")

    frame_times = [point.source_time_sec for point in points]
    selected: list[tuple[float, FramePoint]] = []
    target_index = 0
    while True:
        target = target_index * every_sec
        if target >= duration_sec or target > frame_times[-1]:
            break
        frame_index = bisect.bisect_left(frame_times, target)
        if frame_index >= len(points):
            break
        point = points[frame_index]
        if selected and point.decode_index == selected[-1][1].decode_index:
            raise FrameSamplingError(
                "The sampling interval maps multiple targets to the same frame; "
                "choose a larger --every-sec value."
            )
        selected.append((target, point))
        target_index += 1

    if not selected:
        raise FrameSamplingError("No frame could be selected in the source bounds.")
    return selected


def frame_selection_expression(frame_indices: list[int]) -> str:
    """Build an FFmpeg ``select`` expression matching exactly these frame numbers.

    The terms are summed as a balanced tree: FFmpeg's expression parser recurses
    once per ``+`` in a flat chain and fails beyond roughly 100 terms, whereas a
    balanced tree keeps nesting depth logarithmic in the number of frames.
    """
    if not frame_indices:
        raise FrameSamplingError("At least one frame must be selected.")
    if len(frame_indices) == 1:
        return f"eq(n\\,{frame_indices[0]})"
    middle = len(frame_indices) // 2
    left = frame_selection_expression(frame_indices[:middle])
    right = frame_selection_expression(frame_indices[middle:])
    return f"({left}+{right})"


def _extract_frames(
    input_path: Path,
    selected: list[tuple[float, FramePoint]],
    staging_directory: Path,
    *,
    ffmpeg_executable: str,
) -> list[Path]:
    ffmpeg = resolve_executable(ffmpeg_executable, FrameSamplingError)
    expression = frame_selection_expression(
        [point.decode_index for _, point in selected]
    )
    output_pattern = staging_directory / "frame_%04d.jpg"
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-noautorotate",
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
        "-vf",
        f"select={expression}",
        "-fps_mode",
        "vfr",
        "-q:v",
        "2",
        "-start_number",
        "0",
        str(output_pattern),
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=600,
        )
    except subprocess.TimeoutExpired as exc:
        raise FrameSamplingError(
            f"ffmpeg timed out while sampling '{input_path}'."
        ) from exc
    if completed.returncode != 0:
        detail = completed.stderr.strip() or "unknown ffmpeg error"
        raise FrameSamplingError(f"Unable to extract sampled frames: {detail}")

    frame_paths = sorted(staging_directory.glob("frame_*.jpg"))
    if len(frame_paths) != len(selected):
        raise FrameSamplingError(
            f"Expected {len(selected)} JPEG frames but ffmpeg wrote {len(frame_paths)}."
        )
    return frame_paths


def _format_timestamp(seconds: float) -> str:
    total_milliseconds = round(seconds * 1000)
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}.{milliseconds:03d}"


def _contact_sheet(
    frame_paths: list[Path],
    selected: list[tuple[float, FramePoint]],
    destination: Path,
    *,
    thumbnail_width_px: int = 320,
) -> tuple[int, int]:
    columns = min(4, max(1, math.ceil(math.sqrt(len(frame_paths)))))
    rows = math.ceil(len(frame_paths) / columns)
    label_height = 30

    rendered: list[Image.Image] = []
    for path in frame_paths:
        with Image.open(path) as source:
            image = source.convert("RGB")
            height = max(1, round(image.height * thumbnail_width_px / image.width))
            rendered.append(
                image.resize(
                    (thumbnail_width_px, height),
                    resample=Image.Resampling.LANCZOS,
                )
            )
    image_height = max(image.height for image in rendered)
    cell_height = image_height + label_height
    sheet = Image.new(
        "RGB",
        (columns * thumbnail_width_px, rows * cell_height),
        color=(20, 20, 20),
    )
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    for index, (image, (_, point)) in enumerate(zip(rendered, selected, strict=True)):
        column = index % columns
        row = index // columns
        x = column * thumbnail_width_px
        y = row * cell_height
        sheet.paste(image, (x, y + (image_height - image.height) // 2))
        label = f"source {_format_timestamp(point.source_time_sec)}"
        draw.text((x + 8, y + image_height + 5), label, fill="white", font=font)

    sheet.save(destination, format="JPEG", quality=90, optimize=True)
    return columns, rows


def sample_frames(
    input_path: str | Path,
    output_directory: str | Path,
    *,
    every_sec: float,
    ffprobe_executable: str = "ffprobe",
    ffmpeg_executable: str = "ffmpeg",
) -> Path:
    """Create sampled JPEGs, a manifest, and a labeled contact sheet."""
    source = Path(input_path)
    destination = Path(output_directory)
    if destination.exists():
        raise FrameSamplingError(
            f"Output already exists; refusing to overwrite: '{destination}'."
        )
    if not math.isfinite(every_sec) or every_sec <= 0:
        raise FrameSamplingError(
            "--every-sec must be a finite number greater than zero."
        )

    source_report = inspect_video(source, ffprobe_executable=ffprobe_executable)
    duration_sec = float(source_report["source_video"]["duration_sec"])
    time_base, stream_start_sec, points = read_frame_timeline(
        source,
        ffprobe_executable=ffprobe_executable,
    )
    selected = select_frame_points(
        points,
        duration_sec=duration_sec,
        every_sec=every_sec,
    )

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    try:
        frame_paths = _extract_frames(
            source,
            selected,
            staging,
            ffmpeg_executable=ffmpeg_executable,
        )
        contact_sheet_path = staging / "contact_sheet.jpg"
        columns, rows = _contact_sheet(frame_paths, selected, contact_sheet_path)

        video_stream = source_report["probe"]["video_stream"]
        frames = []
        for index, ((target, point), frame_path) in enumerate(
            zip(selected, frame_paths, strict=True)
        ):
            frames.append(
                {
                    "id": f"frame_{index:04d}",
                    "path": frame_path.name,
                    "decode_index": point.decode_index,
                    "target_time_sec": target,
                    "source_time_sec": point.source_time_sec,
                    "selection_offset_sec": point.source_time_sec - target,
                    "pts": point.pts,
                    "pts_time_sec": point.pts_time_sec,
                    "time_base": time_base,
                    "width_px": video_stream["width_px"],
                    "height_px": video_stream["height_px"],
                }
            )

        manifest = {
            "schema_version": "1.0",
            "source_video": {
                **source_report["source_video"],
                "stream_start_time_sec": stream_start_sec,
                "time_base": time_base,
            },
            "sampling": {
                "every_sec": every_sec,
                "selection_policy": "first_frame_at_or_after_target",
                "frame_count": len(frames),
            },
            "frames": frames,
            "contact_sheet": {
                "path": contact_sheet_path.name,
                "columns": columns,
                "rows": rows,
                "label_timebase": "source_time_sec",
            },
        }
        manifest_path = staging / "frames_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(staging, destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return destination / "frames_manifest.json"


def read_presentation_times(
    input_path: Path,
    *,
    ffprobe_executable: str,
) -> list[float]:
    """Sorted source-relative presentation times of the first video stream.

    Reads packet timestamps without decoding (much faster than
    :func:`read_frame_timeline`); use it when only frame *times* are needed,
    not decode indices. Times are relative to the stream start time, as in
    :func:`read_frame_timeline`.
    """
    ffprobe = resolve_executable(ffprobe_executable, FrameSamplingError)
    command = [
        ffprobe, "-v", "error", "-select_streams", "v:0", "-show_packets",
        "-show_streams", "-show_format", "-show_entries",
        "packet=pts_time:stream=start_time:format=start_time", "-of", "json",
        str(input_path),
    ]  # fmt: skip
    try:
        completed = subprocess.run(
            command, check=False, capture_output=True, text=True, timeout=600
        )
    except subprocess.TimeoutExpired as exc:
        raise FrameSamplingError(
            f"ffprobe timed out while reading packet timestamps from '{input_path}'."
        ) from exc
    if completed.returncode != 0:
        detail = completed.stderr.strip() or "unknown ffprobe error"
        raise FrameSamplingError(f"Unable to read packet timestamps: {detail}")
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise FrameSamplingError("ffprobe returned invalid packet JSON.") from exc
    times = sorted(
        value
        for packet in payload.get("packets", [])
        if (value := optional_float(packet.get("pts_time"))) is not None
    )
    if not times:
        raise FrameSamplingError("No video packet has a usable PTS timestamp.")
    streams = payload.get("streams", [])
    start = optional_float(streams[0].get("start_time")) if streams else None
    if start is None:
        start = optional_float(payload.get("format", {}).get("start_time"))
    if start is None:
        start = times[0]
    relative = [0.0 if -1e-6 < t - start < 0 else t - start for t in times]
    return [t for t in relative if t >= 0]
