"""Timestamp-aware FFmpeg extraction for approved source-video segments."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from basketvision.annotation.schema import SourceVideo
from basketvision.annotation.storage import SegmentStorageError, load_manifest
from basketvision.video.metadata import VideoInspectionError, inspect_video

PRECISE_DURATION_TOLERANCE_SEC = 0.1


class ExtractionMode(StrEnum):
    PRECISE = "precise"
    STREAM_COPY = "stream-copy"


class SegmentExtractionError(VideoInspectionError):
    """Raised when an approved segment cannot be extracted safely."""


@dataclass(frozen=True)
class TimeMapping:
    """Affine mapping between one extracted clip and its source timeline."""

    source_start_sec: float
    source_end_sec: float

    def __post_init__(self) -> None:
        if not all(
            math.isfinite(value)
            for value in (self.source_start_sec, self.source_end_sec)
        ):
            raise SegmentExtractionError("Time-mapping bounds must be finite.")
        if self.source_start_sec < 0 or self.source_end_sec <= self.source_start_sec:
            raise SegmentExtractionError("Time-mapping bounds are invalid.")

    def local_to_source(self, local_time_sec: float) -> float:
        self._validate_local(local_time_sec)
        return self.source_start_sec + local_time_sec

    def source_to_local(self, source_time_sec: float) -> float:
        if not math.isfinite(source_time_sec):
            raise SegmentExtractionError("Source time must be finite.")
        if not self.source_start_sec <= source_time_sec <= self.source_end_sec:
            raise SegmentExtractionError("Source time lies outside the segment bounds.")
        return source_time_sec - self.source_start_sec

    def _validate_local(self, local_time_sec: float) -> None:
        if not math.isfinite(local_time_sec):
            raise SegmentExtractionError("Local time must be finite.")
        if not 0 <= local_time_sec <= self.duration_sec:
            raise SegmentExtractionError("Local time lies outside the segment bounds.")

    @property
    def duration_sec(self) -> float:
        return self.source_end_sec - self.source_start_sec


def _resolve_executable(executable: str) -> str:
    resolved = shutil.which(executable)
    if resolved is None:
        raise SegmentExtractionError(
            f"Required executable '{executable}' was not found on PATH."
        )
    return resolved


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ffmpeg_version(ffmpeg: str) -> str:
    completed = subprocess.run(
        [ffmpeg, "-version"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if completed.returncode != 0:
        raise SegmentExtractionError("Unable to read the FFmpeg version.")
    return completed.stdout.splitlines()[0].strip()


def _build_command(
    ffmpeg: str,
    source: Path,
    destination: Path,
    mapping: TimeMapping,
    mode: ExtractionMode,
) -> list[str]:
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{mapping.source_start_sec:.9f}",
        "-i",
        str(source),
        "-t",
        f"{mapping.duration_sec:.9f}",
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-sn",
        "-dn",
        "-map_metadata",
        "0",
    ]
    if mode is ExtractionMode.PRECISE:
        command.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-fps_mode",
                "passthrough",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
            ]
        )
    else:
        command.extend(["-c", "copy"])
    command.extend(
        [
            "-avoid_negative_ts",
            "make_zero",
            "-movflags",
            "+faststart",
            "-y",
            str(destination),
        ]
    )
    return command


def _run_extraction(command: list[str], *, source: Path) -> float:
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=1800,
        )
    except subprocess.TimeoutExpired as exc:
        raise SegmentExtractionError(
            f"FFmpeg timed out while extracting a segment from '{source}'."
        ) from exc
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        detail = completed.stderr.strip() or "unknown FFmpeg error"
        raise SegmentExtractionError(f"Unable to extract segment: {detail}")
    return elapsed


def _source_from_report(report: dict[str, object]) -> SourceVideo:
    source = report["source_video"]
    if not isinstance(source, dict):
        raise SegmentExtractionError("The inspected source metadata is invalid.")
    return SourceVideo(
        id=str(source["id"]),
        path=str(source["path"]),
        duration_sec=float(source["duration_sec"]),
    )


def _segment_record(
    *,
    segment_id: str,
    difficulty: str,
    notes: str,
    mapping: TimeMapping,
    output_name: str,
    output_report: dict[str, object],
    elapsed_sec: float,
    mode: ExtractionMode,
) -> dict[str, object]:
    output_source = output_report["source_video"]
    output_probe = output_report["probe"]
    assert isinstance(output_source, dict)
    assert isinstance(output_probe, dict)
    video_stream = output_probe["video_stream"]
    assert isinstance(video_stream, dict)
    video_timing = video_stream["timing"]
    assert isinstance(video_timing, dict)
    measured_duration_sec = float(output_source["duration_sec"])
    media_start_time_sec = float(video_timing["start_time_sec"] or 0.0)
    duration_error_sec = measured_duration_sec - mapping.duration_sec
    if (
        mode is ExtractionMode.PRECISE
        and abs(duration_error_sec) > PRECISE_DURATION_TOLERANCE_SEC
    ):
        raise SegmentExtractionError(
            f"Precise output '{segment_id}' duration differs from the request by "
            f"{duration_error_sec:.6f} seconds, exceeding the "
            f"{PRECISE_DURATION_TOLERANCE_SEC:.3f}-second tolerance."
        )

    boundary_accuracy = (
        "frame_accurate_reencode"
        if mode is ExtractionMode.PRECISE
        else "keyframe_limited_stream_copy"
    )
    return {
        "id": segment_id,
        "difficulty": difficulty,
        "notes": notes,
        "source_start_sec": mapping.source_start_sec,
        "source_end_sec": mapping.source_end_sec,
        "requested_duration_sec": mapping.duration_sec,
        "output": {
            "path": output_name,
            "sha256": output_source["sha256"],
            "size_bytes": output_source["size_bytes"],
            "duration_sec": measured_duration_sec,
            "duration_error_sec": duration_error_sec,
            "media_start_time_sec": media_start_time_sec,
            "video_codec": video_stream["codec_name"],
            "width_px": video_stream["width_px"],
            "height_px": video_stream["height_px"],
            "has_audio": output_probe["has_audio"],
        },
        "time_mapping": {
            "local_start_sec": 0.0,
            "local_end_sec": measured_duration_sec,
            "media_pts_origin_sec": media_start_time_sec,
            "source_origin_sec": mapping.source_start_sec,
            "local_to_source": "source_time_sec = local_time_sec + source_origin_sec",
            "source_to_local": "local_time_sec = source_time_sec - source_origin_sec",
            "media_pts_to_local": (
                "local_time_sec = media_pts_sec - media_pts_origin_sec"
            ),
            "media_pts_to_source": (
                "source_time_sec = media_pts_sec - media_pts_origin_sec "
                "+ source_origin_sec"
            ),
        },
        "extraction": {
            "mode": mode.value,
            "boundary_accuracy": boundary_accuracy,
            "duration_tolerance_sec": (
                PRECISE_DURATION_TOLERANCE_SEC
                if mode is ExtractionMode.PRECISE
                else None
            ),
            "duration_check": (
                "passed" if mode is ExtractionMode.PRECISE else "not_applicable"
            ),
            "elapsed_sec": elapsed_sec,
        },
    }


def extract_segments(
    input_path: str | Path,
    segment_manifest_path: str | Path,
    output_directory: str | Path,
    *,
    mode: ExtractionMode | str = ExtractionMode.PRECISE,
    ffprobe_executable: str = "ffprobe",
    ffmpeg_executable: str = "ffmpeg",
) -> Path:
    """Extract a complete approved manifest into a new atomic output directory."""
    source = Path(input_path)
    manifest_path = Path(segment_manifest_path)
    destination = Path(output_directory)
    if destination.exists():
        raise SegmentExtractionError(
            f"Output already exists; refusing to overwrite: '{destination}'."
        )
    try:
        extraction_mode = ExtractionMode(mode)
    except ValueError as exc:
        raise SegmentExtractionError(f"Unsupported extraction mode: '{mode}'.") from exc

    source_report = inspect_video(source, ffprobe_executable=ffprobe_executable)
    source_video = _source_from_report(source_report)
    try:
        manifest = load_manifest(manifest_path, source_video)
    except SegmentStorageError as exc:
        raise SegmentExtractionError(str(exc)) from exc
    if not manifest.is_complete:
        raise SegmentExtractionError(
            "The segment manifest is incomplete and cannot be extracted."
        )

    ffmpeg = _resolve_executable(ffmpeg_executable)
    ffmpeg_version = _ffmpeg_version(ffmpeg)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    try:
        records: list[dict[str, object]] = []
        for segment in manifest.segments:
            mapping = TimeMapping(segment.start_sec, segment.end_sec)
            output_name = f"{segment.id}.mp4"
            output_path = staging / output_name
            command = _build_command(
                ffmpeg,
                source,
                output_path,
                mapping,
                extraction_mode,
            )
            elapsed_sec = _run_extraction(command, source=source)
            output_report = inspect_video(
                output_path,
                ffprobe_executable=ffprobe_executable,
            )
            records.append(
                _segment_record(
                    segment_id=segment.id,
                    difficulty=segment.difficulty.value,
                    notes=segment.notes,
                    mapping=mapping,
                    output_name=output_name,
                    output_report=output_report,
                    elapsed_sec=elapsed_sec,
                    mode=extraction_mode,
                )
            )

        extraction_manifest = {
            "schema_version": "1.0",
            "source_video": source_report["source_video"],
            "segment_selection": {
                "path": manifest_path.as_posix(),
                "sha256": _sha256(manifest_path),
                "schema_version": manifest.schema_version,
                "selection_mode": manifest.selection_mode.value,
            },
            "tool": {
                "ffmpeg_version": ffmpeg_version,
                "mode": extraction_mode.value,
                "settings": (
                    {
                        "video_codec": "libx264",
                        "preset": "medium",
                        "crf": 18,
                        "pixel_format": "yuv420p",
                        "fps_mode": "passthrough",
                        "audio_codec": "aac",
                        "audio_bitrate": "192k",
                    }
                    if extraction_mode is ExtractionMode.PRECISE
                    else {"video_codec": "copy", "audio_codec": "copy"}
                ),
            },
            "segments": records,
        }
        extraction_manifest_path = staging / "segments_manifest.json"
        extraction_manifest_path.write_text(
            json.dumps(extraction_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(staging, destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return destination / "segments_manifest.json"
