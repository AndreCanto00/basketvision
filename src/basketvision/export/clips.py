"""Individual event clips from ``events.json`` (TASK 017).

* ``made`` → ``made/``; ``uncertain`` → ``review/``; ``missed`` → nothing,
  unless ``include_missed`` (debug opt-in) → ``debug_missed/``.
* Window: the event's ``clip`` from ``events.json`` ([anchor − 8 s, anchor
  + 4 s] clipped to the source); nothing is recomputed here.
* File names derive from the unique event ID, so they never collide; clips
  of nearby events may overlap in time and are still exported individually
  (merging overlaps belongs to the montage, TASK 018). Overlaps are recorded.
* Encoding: accurate seek and re-encode to H.264 (+ AAC when the source has
  audio) at the original resolution, no filters, VFR timing passed through.
* The manifest maps clip time to source time through the first source frame
  at or after the window start (``first_frame_source_sec``).
* Every clip is probed after writing: duration vs window, codecs, resolution,
  and audio/video duration drift when there is audio. A failed check aborts
  the export; nothing is moved into place.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, ValidationError

from basketvision.config import ConfigError, StrictConfig
from basketvision.errors import BasketVisionError
from basketvision.events.schema import Event, EventsManifest, EventStatus
from basketvision.utils.files import atomic_write_text, sha256_file
from basketvision.utils.process import resolve_executable, tool_version
from basketvision.video.metadata import inspect_video
from basketvision.video.sampling import read_frame_timeline

DEFAULT_CLIPS_CONFIG = Path("configs/clips.yaml")
DIRECTORIES = {
    EventStatus.MADE: "made",
    EventStatus.UNCERTAIN: "review",
    EventStatus.MISSED: "debug_missed",
}


class ClipExportError(BasketVisionError):
    """Raised when clips cannot be exported or fail their checks."""


class ClipsConfig(StrictConfig):
    schema_version: Literal["1.0"]
    video_codec: Literal["libx264"]
    preset: str = Field(min_length=1)
    crf: int = Field(ge=0, le=51)
    audio_codec: Literal["aac"]
    audio_bitrate: str = Field(pattern=r"^\d+k$")
    max_duration_error_sec: float = Field(gt=0)
    max_audio_video_drift_sec: float = Field(gt=0)
    ffmpeg_timeout_sec: int = Field(gt=0)


def load_clips_config(path: str | Path) -> ClipsConfig:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return ClipsConfig.model_validate(payload)
    except OSError as exc:
        raise ConfigError(f"Unable to read '{config_path}': {exc}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(f"Invalid clips config '{config_path}': {exc}") from exc


def clip_name(event: Event) -> str:
    return f"{event.id}_{event.status.value}_{event.anchor_sec:08.3f}s.mp4"


def overlaps(events: list[Event]) -> dict[str, list[str]]:
    """Event IDs whose clip windows overlap each event's window."""
    result: dict[str, list[str]] = {e.id: [] for e in events}
    for a in events:
        for b in events:
            if (
                a.id != b.id
                and a.clip.start_sec < b.clip.end_sec
                and (b.clip.start_sec < a.clip.end_sec)
            ):
                result[a.id].append(b.id)
    return result


def build_command(
    ffmpeg: str,
    source: Path,
    destination: Path,
    start_sec: float,
    end_sec: float,
    config: ClipsConfig,
    *,
    has_audio: bool,
) -> list[str]:
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
        "-ss", f"{start_sec:.6f}", "-i", str(source),
        "-t", f"{end_sec - start_sec:.6f}",
        "-map", "0:v:0", "-sn", "-dn", "-map_metadata", "-1",
        "-c:v", config.video_codec, "-preset", config.preset,
        "-crf", str(config.crf), "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
    ]  # fmt: skip
    if has_audio:
        command += ["-map", "0:a:0", "-c:a", config.audio_codec,
                    "-b:a", config.audio_bitrate]  # fmt: skip
    command += ["-avoid_negative_ts", "make_zero", "-movflags", "+faststart",
                "-y", str(destination)]  # fmt: skip
    return command


def probe_clip(ffprobe: str, path: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [
            ffprobe, "-v", "error", "-show_entries",
            "format=duration:stream=codec_type,codec_name,width,height,duration",
            "-of", "json", str(path),
        ],
        check=False, capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    if completed.returncode != 0:
        raise ClipExportError(f"ffprobe failed on '{path}': {completed.stderr}")
    data = json.loads(completed.stdout)
    video = next(s for s in data["streams"] if s["codec_type"] == "video")
    audio = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    return {
        "duration_sec": float(data["format"]["duration"]),
        "video_codec": video["codec_name"],
        "width_px": int(video["width"]),
        "height_px": int(video["height"]),
        "video_duration_sec": float(video.get("duration", data["format"]["duration"])),
        "audio_codec": None if audio is None else audio["codec_name"],
        "audio_duration_sec": None
        if audio is None
        else float(audio.get("duration", data["format"]["duration"])),
    }


def check_clip(
    probe: dict[str, Any],
    expected_sec: float,
    size: tuple[int, int],
    has_audio: bool,
    config: ClipsConfig,
) -> dict[str, Any]:
    """Checks for one clip; raises on the first failure."""
    duration_error = probe["duration_sec"] - expected_sec
    if abs(duration_error) > config.max_duration_error_sec:
        raise ClipExportError(
            f"clip lasts {probe['duration_sec']:.3f} s, expected {expected_sec:.3f} s"
        )
    if probe["video_codec"] != "h264":
        raise ClipExportError(f"unexpected video codec {probe['video_codec']}")
    if (probe["width_px"], probe["height_px"]) != size:
        raise ClipExportError("clip resolution differs from the source")
    drift = None
    if has_audio:
        if probe["audio_codec"] != "aac":
            raise ClipExportError("the source has audio but the clip has no AAC track")
        drift = probe["audio_duration_sec"] - probe["video_duration_sec"]
        if abs(drift) > config.max_audio_video_drift_sec:
            raise ClipExportError(f"audio/video duration drift {drift:+.3f} s")
    elif probe["audio_codec"] is not None:
        raise ClipExportError("the clip has audio although the source has none")
    return {
        "duration_error_sec": round(duration_error, 3),
        "audio_video_drift_sec": None if drift is None else round(drift, 3),
    }


def _render_report(manifest: dict[str, Any]) -> str:
    lines = [
        "# Event clips",
        "",
        f"Generated {manifest['created_at_utc']} from `{manifest['events_path']}`. "
        f"Source `{manifest['source_video']['path']}` "
        f"({manifest['source_video']['width_px']}×"
        f"{manifest['source_video']['height_px']}, audio: "
        f"{'yes' if manifest['source_video']['has_audio'] else 'none in source'}). "
        "Individual clips; overlapping windows are not merged here (montage, "
        "TASK 018).",
        "",
        "| Event | Status | Clip | Source window (s) | First frame (s) | Anchor (s) | "
        "Anchor in clip (s) | Duration (s) | Overlaps |",
        "|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    for clip in manifest["clips"]:
        lines.append(
            f"| {clip['event_id']} | {clip['status']} | `{clip['path']}` | "
            f"{clip['source_start_sec']:.3f}–{clip['source_end_sec']:.3f} | "
            f"{clip['first_frame_source_sec']:.3f} | "
            f"{clip['anchor_sec']:.3f} ({clip['anchor_type']}) | "
            f"{clip['anchor_offset_in_clip_sec']:.3f} | "
            f"{clip['probe']['duration_sec']:.3f} | "
            f"{', '.join(clip['overlaps_with']) or '–'} |"
        )
    for skipped in manifest["not_exported"]:
        lines.append(
            f"| {skipped['event_id']} | {skipped['status']} | not exported "
            f"({skipped['reason']}) | | | | | | |"
        )
    return "\n".join(lines) + "\n"


def export_clips(
    events_path: str | Path,
    output_directory: str | Path,
    *,
    config_path: str | Path = DEFAULT_CLIPS_CONFIG,
    include_missed: bool = False,
    source_path: str | Path | None = None,
    ffmpeg_executable: str = "ffmpeg",
    ffprobe_executable: str = "ffprobe",
) -> Path:
    destination = Path(output_directory)
    if destination.exists():
        raise ClipExportError(
            f"Output already exists; refusing to overwrite: '{destination}'."
        )
    config = load_clips_config(config_path)
    events_file = Path(events_path)
    try:
        manifest = EventsManifest.model_validate_json(events_file.read_text("utf-8"))
    except (OSError, ValidationError) as exc:
        raise ClipExportError(f"Unable to load events: {exc}") from exc
    source = Path(source_path or manifest.source_video.path)
    report = inspect_video(source)
    if report["source_video"]["id"] != manifest.source_video.id:
        raise ClipExportError("The video file does not match events.json.")
    stream = report["probe"]["video_stream"]
    size = (int(stream["width_px"]), int(stream["height_px"]))
    has_audio = bool(report["probe"]["has_audio"])
    ffmpeg = resolve_executable(ffmpeg_executable, ClipExportError)
    ffprobe = resolve_executable(ffprobe_executable, ClipExportError)

    _, _, timeline = read_frame_timeline(source, ffprobe_executable=ffprobe)
    frame_times = [p.source_time_sec for p in timeline]

    selected = [
        e
        for e in manifest.events
        if e.status is not EventStatus.MISSED or include_missed
    ]
    overlapping = overlaps(selected)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    try:
        clips = []
        for event in selected:
            folder = staging / DIRECTORIES[event.status]
            folder.mkdir(exist_ok=True)
            relative = f"{DIRECTORIES[event.status]}/{clip_name(event)}"
            path = staging / relative
            start, end = event.clip.start_sec, event.clip.end_sec
            command = build_command(
                ffmpeg, source, path, start, end, config, has_audio=has_audio
            )
            started = time.perf_counter()
            try:
                completed = subprocess.run(
                    command, check=False, capture_output=True, text=True,
                    timeout=config.ffmpeg_timeout_sec,
                )  # fmt: skip
            except subprocess.TimeoutExpired as exc:
                raise ClipExportError(f"FFmpeg timed out on {event.id}") from exc
            if completed.returncode != 0:
                raise ClipExportError(
                    f"FFmpeg failed on {event.id}: {completed.stderr.strip()}"
                )
            first_frame = next(
                (ft for ft in frame_times if ft >= start - 1e-6), frame_times[-1]
            )
            probe = probe_clip(ffprobe, path)
            try:
                checks = check_clip(probe, end - start, size, has_audio, config)
            except ClipExportError as exc:
                raise ClipExportError(f"{event.id}: {exc}") from exc
            clips.append(
                {
                    "event_id": event.id,
                    "status": event.status.value,
                    "kind": "individual",
                    "path": relative,
                    "sha256": sha256_file(path),
                    "source_start_sec": start,
                    "source_end_sec": end,
                    "anchor_sec": event.anchor_sec,
                    "anchor_type": event.anchor_type.value,
                    # Clip time 0 is the first source frame at or after the
                    # window start: source_time = first_frame + clip_time.
                    "first_frame_source_sec": first_frame,
                    "anchor_offset_in_clip_sec": round(
                        event.anchor_sec - first_frame, 3
                    ),
                    "overlaps_with": overlapping[event.id],
                    "probe": probe,
                    "checks": checks,
                    "encode_sec": round(time.perf_counter() - started, 2),
                }
            )
        payload = {
            "schema_version": "1.0",
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "events_path": events_file.as_posix(),
            "events_sha256": sha256_file(events_file),
            "events_run_id": manifest.run.id,
            "source_video": {
                **manifest.source_video.model_dump(mode="json"),
                "width_px": size[0],
                "height_px": size[1],
                "has_audio": has_audio,
            },
            "config_path": str(config_path),
            "config": config.model_dump(mode="json"),
            "ffmpeg_version": tool_version(ffmpeg, ClipExportError),
            "include_missed": include_missed,
            "clips": clips,
            "not_exported": [
                {
                    "event_id": e.id,
                    "status": e.status.value,
                    "reason": "missed (no debug opt-in)",
                }
                for e in manifest.events
                if e not in selected
            ],
        }
        atomic_write_text(
            staging / "clips_manifest.json", json.dumps(payload, indent=1) + "\n"
        )
        atomic_write_text(staging / "README.md", _render_report(payload))
        os.replace(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination
