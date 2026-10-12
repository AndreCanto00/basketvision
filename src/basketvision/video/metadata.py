"""Inspect MP4 metadata through ffprobe without decoding video frames."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any


class VideoInspectionError(RuntimeError):
    """Raised when video metadata cannot be inspected safely."""


def _optional_int(value: object) -> int | None:
    if value in (None, "", "N/A"):
        return None
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _optional_float(value: object) -> float | None:
    if value in (None, "", "N/A"):
        return None
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return None


def _rational(value: object) -> dict[str, int | float | str | None]:
    raw = str(value) if value not in (None, "") else "0/0"
    try:
        numerator_text, denominator_text = raw.split("/", maxsplit=1)
        numerator = int(numerator_text)
        denominator = int(denominator_text)
    except (TypeError, ValueError):
        return {
            "raw": raw,
            "numerator": None,
            "denominator": None,
            "value": None,
        }

    result: float | None = None
    if denominator != 0:
        result = numerator / denominator
    return {
        "raw": raw,
        "numerator": numerator,
        "denominator": denominator,
        "value": result,
    }


def _rotation_degrees(stream: Mapping[str, Any]) -> int | None:
    for side_data in stream.get("side_data_list", []):
        if isinstance(side_data, Mapping) and "rotation" in side_data:
            rotation = _optional_float(side_data["rotation"])
            if rotation is not None:
                return int(round(rotation))

    tags = stream.get("tags", {})
    if isinstance(tags, Mapping):
        rotation = _optional_float(tags.get("rotate"))
        if rotation is not None:
            return int(round(rotation))
    return None


def _timing(stream: Mapping[str, Any]) -> dict[str, int | float | str | None]:
    return {
        "time_base": stream.get("time_base"),
        "start_pts": _optional_int(stream.get("start_pts")),
        "start_time_sec": _optional_float(stream.get("start_time")),
        "duration_ts": _optional_int(stream.get("duration_ts")),
        "duration_sec": _optional_float(stream.get("duration")),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_executable(executable: str) -> str:
    resolved = shutil.which(executable)
    if resolved is None:
        raise VideoInspectionError(
            f"Required executable '{executable}' was not found on PATH. "
            "Install FFmpeg/ffprobe and retry."
        )
    return resolved


def _run_ffprobe(path: Path, executable: str) -> tuple[dict[str, Any], str]:
    resolved = _resolve_executable(executable)
    command = [
        resolved,
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-of",
        "json",
        str(path),
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired as exc:
        raise VideoInspectionError(
            f"ffprobe timed out while inspecting '{path}'."
        ) from exc

    if completed.returncode != 0:
        detail = completed.stderr.strip() or "unknown ffprobe error"
        raise VideoInspectionError(
            f"Unable to inspect '{path}' as a supported MP4: {detail}"
        )

    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise VideoInspectionError("ffprobe returned invalid JSON metadata.") from exc
    if not isinstance(payload, dict):
        raise VideoInspectionError("ffprobe returned an unexpected metadata shape.")

    version = subprocess.run(
        [resolved, "-version"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    version_line = version.stdout.splitlines()[0] if version.stdout else "unknown"
    return payload, version_line


def build_video_report(
    payload: Mapping[str, Any],
    *,
    source_path: Path,
    sha256: str,
    size_bytes: int,
    ffprobe_version: str,
) -> dict[str, Any]:
    """Convert raw ffprobe JSON into the stable TASK 002 report contract."""
    streams = payload.get("streams", [])
    if not isinstance(streams, list):
        raise VideoInspectionError("ffprobe metadata does not contain a stream list.")

    video_streams = [
        stream
        for stream in streams
        if isinstance(stream, Mapping) and stream.get("codec_type") == "video"
    ]
    if not video_streams:
        raise VideoInspectionError("The input contains no video stream.")
    video = video_streams[0]
    codec_name = video.get("codec_name")
    if codec_name in (None, "", "unknown"):
        raise VideoInspectionError("The video codec is missing or unsupported.")
    width_px = _optional_int(video.get("width"))
    height_px = _optional_int(video.get("height"))
    if not width_px or not height_px:
        raise VideoInspectionError("The video stream has no valid pixel dimensions.")

    audio_streams = [
        stream
        for stream in streams
        if isinstance(stream, Mapping) and stream.get("codec_type") == "audio"
    ]
    audio_reports = [
        {
            "stream_index": _optional_int(stream.get("index")),
            "codec_name": stream.get("codec_name"),
            "profile": stream.get("profile"),
            "sample_format": stream.get("sample_fmt"),
            "sample_rate_hz": _optional_int(stream.get("sample_rate")),
            "channels": _optional_int(stream.get("channels")),
            "channel_layout": stream.get("channel_layout"),
            "bit_rate_bps": _optional_int(stream.get("bit_rate")),
            "timing": _timing(stream),
        }
        for stream in audio_streams
    ]

    format_data = payload.get("format", {})
    if not isinstance(format_data, Mapping):
        format_data = {}
    format_name = format_data.get("format_name")
    format_names = str(format_name).split(",") if format_name else []
    if "mp4" not in format_names:
        raise VideoInspectionError(
            f"The probed container is not MP4 (reported format: {format_name!r})."
        )
    duration_sec = _optional_float(format_data.get("duration"))
    if duration_sec is None:
        duration_sec = _optional_float(video.get("duration"))
    if duration_sec is None or duration_sec <= 0:
        raise VideoInspectionError("The video duration is missing or not positive.")

    format_tags = format_data.get("tags", {})
    if not isinstance(format_tags, Mapping):
        format_tags = {}

    video_report = {
        "stream_index": _optional_int(video.get("index")),
        "codec_name": codec_name,
        "codec_long_name": video.get("codec_long_name"),
        "profile": video.get("profile"),
        "level": _optional_int(video.get("level")),
        "pixel_format": video.get("pix_fmt"),
        "width_px": width_px,
        "height_px": height_px,
        "coded_width_px": _optional_int(video.get("coded_width")),
        "coded_height_px": _optional_int(video.get("coded_height")),
        "nominal_frame_rate": _rational(video.get("r_frame_rate")),
        "average_frame_rate": _rational(video.get("avg_frame_rate")),
        "frame_count": _optional_int(video.get("nb_frames")),
        "rotation_degrees": _rotation_degrees(video),
        "timing": _timing(video),
    }

    return {
        "schema_version": "1.0",
        "source_video": {
            "id": sha256[:16],
            "path": source_path.as_posix(),
            "sha256": sha256,
            "size_bytes": size_bytes,
            "duration_sec": duration_sec,
        },
        "probe": {
            "tool": {"name": "ffprobe", "version": ffprobe_version},
            "format": {
                "name": format_name,
                "long_name": format_data.get("format_long_name"),
                "major_brand": format_tags.get("major_brand"),
                "compatible_brands": format_tags.get("compatible_brands"),
                "start_time_sec": _optional_float(format_data.get("start_time")),
                "duration_sec": duration_sec,
                "bit_rate_bps": _optional_int(format_data.get("bit_rate")),
            },
            "video_stream": video_report,
            "has_audio": bool(audio_reports),
            "audio_streams": audio_reports,
        },
    }


def inspect_video(
    input_path: str | Path,
    *,
    ffprobe_executable: str = "ffprobe",
) -> dict[str, Any]:
    """Validate and inspect one MP4, returning a serializable report."""
    path = Path(input_path)
    if not path.exists():
        raise VideoInspectionError(f"Input video does not exist: '{path}'.")
    if not path.is_file():
        raise VideoInspectionError(f"Input video is not a regular file: '{path}'.")
    if path.suffix.lower() != ".mp4":
        raise VideoInspectionError(
            f"Expected an MP4 input with a .mp4 extension, received: '{path}'."
        )

    payload, version = _run_ffprobe(path, ffprobe_executable)
    digest = _sha256(path)
    return build_video_report(
        payload,
        source_path=path,
        sha256=digest,
        size_bytes=path.stat().st_size,
        ffprobe_version=version,
    )


def write_video_report(report: Mapping[str, Any], output_directory: str | Path) -> Path:
    """Write video_report.json once, refusing silent replacement."""
    directory = Path(output_directory)
    if directory.exists() and not directory.is_dir():
        raise VideoInspectionError(
            f"Output path exists and is not a directory: '{directory}'."
        )
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "video_report.json"

    serialized = json.dumps(report, indent=2, sort_keys=True) + "\n"
    try:
        with destination.open("x", encoding="utf-8") as output:
            output.write(serialized)
    except FileExistsError as exc:
        raise VideoInspectionError(
            f"Output already exists; refusing to overwrite: '{destination}'."
        ) from exc
    return destination
