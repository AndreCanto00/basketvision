"""Highlights montage of ``made`` events (TASK 018).

* Only ``made`` events (never ``uncertain`` or ``missed``), by clip window
  from ``events.json``, in chronological order.
* Windows that overlap or are at most ``merge_gap_sec`` apart become one
  piece, so no footage repeats; every event stays listed with the piece that
  covers it.
* One FFmpeg run: an accurately seeked input (``-ss``/``-t``) of the source
  per piece, ``setpts`` (``asetpts`` for audio) and a ``concat`` filter,
  encoded once with the clip settings at the original resolution, no effects.
  Encoding pieces separately and concatenating files is avoided: joins of
  independently encoded files are a common source of A/V drift.
* Piece durations are computed from the source PTS timeline (first frame at
  or after the piece start up to the first frame at or after its end), giving
  the source ↔ output time map in ``montage_manifest.json``; the encoded
  duration is checked against their sum.
* No made event: no MP4, a manifest with ``status: "empty"`` and exit 0.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, ValidationError

from basketvision.config import ConfigError, StrictConfig
from basketvision.errors import BasketVisionError
from basketvision.events.schema import EventsManifest, EventStatus
from basketvision.export.clips import ClipsConfig, load_clips_config, probe_clip
from basketvision.utils.files import atomic_write_text, sha256_file
from basketvision.utils.process import resolve_executable, tool_version
from basketvision.video.metadata import inspect_video
from basketvision.video.sampling import read_presentation_times

DEFAULT_MONTAGE_CONFIG = Path("configs/montage.yaml")
MONTAGE_NAME = "highlights.mp4"


class MontageError(BasketVisionError):
    """Raised when the montage cannot be built or fails its checks."""


class MontageConfig(StrictConfig):
    schema_version: Literal["1.0"]
    encoding_config: Path
    merge_gap_sec: float = Field(ge=0)
    max_duration_error_sec: float = Field(gt=0)


def load_montage_config(path: str | Path) -> MontageConfig:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return MontageConfig.model_validate(payload)
    except OSError as exc:
        raise ConfigError(f"Unable to read '{config_path}': {exc}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(f"Invalid montage config '{config_path}': {exc}") from exc


def merge_windows(
    windows: list[tuple[float, float, str]], merge_gap_sec: float
) -> list[dict[str, Any]]:
    """Chronological pieces from (start, end, event_id) windows."""
    pieces: list[dict[str, Any]] = []
    for start, end, event_id in sorted(windows):
        if pieces and start <= pieces[-1]["source_end_sec"] + merge_gap_sec:
            pieces[-1]["source_end_sec"] = max(pieces[-1]["source_end_sec"], end)
            pieces[-1]["event_ids"].append(event_id)
        else:
            pieces.append(
                {
                    "source_start_sec": start,
                    "source_end_sec": end,
                    "event_ids": [event_id],
                }
            )
    return pieces


def place_pieces(
    pieces: list[dict[str, Any]], frame_times: list[float], source_end_sec: float
) -> list[dict[str, Any]]:
    """Add the PTS-exact first frame, duration and output position of pieces."""
    output = 0.0
    placed = []
    for piece in pieces:
        start, end = piece["source_start_sec"], piece["source_end_sec"]
        inside = [t for t in frame_times if start - 1e-6 <= t < end - 1e-6]
        if not inside:
            raise MontageError(f"No source frame in {start:.3f}–{end:.3f} s.")
        following = [t for t in frame_times if t >= end - 1e-6]
        stop = following[0] if following else source_end_sec
        duration = stop - inside[0]
        placed.append(
            {
                **piece,
                "first_frame_source_sec": inside[0],
                "frames": len(inside),
                "duration_sec": round(duration, 6),
                "output_start_sec": round(output, 6),
                "output_end_sec": round(output + duration, 6),
            }
        )
        output += duration
    return placed


def build_command(
    ffmpeg: str,
    source: Path,
    destination: Path,
    pieces: list[dict[str, Any]],
    encoding: ClipsConfig,
    *,
    has_audio: bool,
) -> list[str]:
    inputs: list[str] = []
    parts = []
    labels = []
    for i, piece in enumerate(pieces):
        a, b = piece["source_start_sec"], piece["source_end_sec"]
        # Accurate input seek per piece: only the needed footage is decoded.
        inputs += ["-ss", f"{a:.6f}", "-t", f"{b - a:.6f}", "-i", str(source)]
        parts.append(f"[{i}:v]setpts=PTS-STARTPTS[v{i}]")
        labels.append(f"[v{i}]")
        if has_audio:
            parts.append(f"[{i}:a]asetpts=PTS-STARTPTS[a{i}]")
            labels.append(f"[a{i}]")
    audio_flag = 1 if has_audio else 0
    parts.append(
        f"{''.join(labels)}concat=n={len(pieces)}:v=1:a={audio_flag}[v]"
        + ("[a]" if has_audio else "")
    )
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
        *inputs, "-filter_complex", ";".join(parts),
        "-map", "[v]", "-c:v", encoding.video_codec, "-preset", encoding.preset,
        "-crf", str(encoding.crf), "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
    ]  # fmt: skip
    if has_audio:
        command += ["-map", "[a]", "-c:a", encoding.audio_codec,
                    "-b:a", encoding.audio_bitrate]  # fmt: skip
    command += [
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        "-y",
        str(destination),
    ]
    return command


def _render_report(manifest: dict[str, Any]) -> str:
    lines = [
        "# Highlights montage",
        "",
        f"Generated {manifest['created_at_utc']} from `{manifest['events_path']}`. "
        "Made events only, chronological, overlapping windows merged.",
        "",
    ]
    if manifest["status"] == "empty":
        lines.append(
            "**No made event: no montage was generated** (this is not an error)."
        )
        return "\n".join(lines) + "\n"
    lines += [
        f"`{manifest['output']['path']}` — "
        f"{manifest['output']['probe']['duration_sec']:.3f} s, "
        f"{manifest['output']['probe']['width_px']}×"
        f"{manifest['output']['probe']['height_px']}, audio: "
        f"{manifest['output']['probe']['audio_codec'] or 'none'}.",
        "",
        "| Piece | Events | Source (s) | First frame (s) | Output (s) |",
        "|---:|---|---|---:|---|",
    ]
    for number, piece in enumerate(manifest["pieces"], start=1):
        lines.append(
            f"| {number} | {', '.join(piece['event_ids'])} | "
            f"{piece['source_start_sec']:.3f}–{piece['source_end_sec']:.3f} | "
            f"{piece['first_frame_source_sec']:.3f} | "
            f"{piece['output_start_sec']:.3f}–{piece['output_end_sec']:.3f} |"
        )
    lines += [
        "",
        f"Excluded events (not made): {len(manifest['excluded_events'])}.",
    ]
    return "\n".join(lines) + "\n"


def build_montage(
    events_path: str | Path,
    output_directory: str | Path,
    *,
    config_path: str | Path = DEFAULT_MONTAGE_CONFIG,
    source_path: str | Path | None = None,
    ffmpeg_executable: str = "ffmpeg",
    ffprobe_executable: str = "ffprobe",
) -> Path:
    destination = Path(output_directory)
    if destination.exists():
        raise MontageError(
            f"Output already exists; refusing to overwrite: '{destination}'."
        )
    config = load_montage_config(config_path)
    encoding = load_clips_config(config.encoding_config)
    events_file = Path(events_path)
    try:
        events = EventsManifest.model_validate_json(events_file.read_text("utf-8"))
    except (OSError, ValidationError) as exc:
        raise MontageError(f"Unable to load events: {exc}") from exc
    source = Path(source_path or events.source_video.path)
    made = [e for e in events.events if e.status is EventStatus.MADE]
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "events_path": events_file.as_posix(),
        "events_sha256": sha256_file(events_file),
        "events_run_id": events.run.id,
        "config_path": str(config_path),
        "config": config.model_dump(mode="json"),
        "encoding": encoding.model_dump(mode="json"),
        "excluded_events": [
            {"event_id": e.id, "status": e.status.value}
            for e in events.events
            if e.status is not EventStatus.MADE
        ],
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    try:
        if not made:
            payload |= {"status": "empty", "pieces": [], "output": None}
        else:
            report = inspect_video(source)
            if report["source_video"]["id"] != events.source_video.id:
                raise MontageError("The video file does not match events.json.")
            has_audio = bool(report["probe"]["has_audio"])
            stream = report["probe"]["video_stream"]
            size = (int(stream["width_px"]), int(stream["height_px"]))
            ffmpeg = resolve_executable(ffmpeg_executable, MontageError)
            ffprobe = resolve_executable(ffprobe_executable, MontageError)
            frame_times = read_presentation_times(source, ffprobe_executable=ffprobe)
            pieces = place_pieces(
                merge_windows(
                    [(e.clip.start_sec, e.clip.end_sec, e.id) for e in made],
                    config.merge_gap_sec,
                ),
                frame_times,
                events.source_video.duration_sec,
            )
            path = staging / MONTAGE_NAME
            command = build_command(
                ffmpeg, source, path, pieces, encoding, has_audio=has_audio
            )
            try:
                completed = subprocess.run(
                    command, check=False, capture_output=True, text=True,
                    timeout=encoding.ffmpeg_timeout_sec,
                )  # fmt: skip
            except subprocess.TimeoutExpired as exc:
                raise MontageError(
                    "FFmpeg timed out while building the montage"
                ) from exc
            if completed.returncode != 0:
                raise MontageError(f"FFmpeg failed: {completed.stderr.strip()}")
            probe = probe_clip(ffprobe, path)
            expected = pieces[-1]["output_end_sec"]
            error = probe["duration_sec"] - expected
            if abs(error) > config.max_duration_error_sec:
                raise MontageError(
                    f"montage lasts {probe['duration_sec']:.3f} s, "
                    f"expected {expected:.3f} s"
                )
            if (
                probe["video_codec"] != "h264"
                or (
                    probe["width_px"],
                    probe["height_px"],
                )
                != size
            ):
                raise MontageError(
                    "montage codec or resolution differs from the source"
                )
            drift = None
            if has_audio:
                if probe["audio_codec"] != "aac":
                    raise MontageError("the source has audio but the montage has none")
                drift = probe["audio_duration_sec"] - probe["video_duration_sec"]
                if abs(drift) > encoding.max_audio_video_drift_sec:
                    raise MontageError(f"audio/video duration drift {drift:+.3f} s")
            payload |= {
                "status": "generated",
                "source_video": {
                    **events.source_video.model_dump(mode="json"),
                    "width_px": size[0],
                    "height_px": size[1],
                    "has_audio": has_audio,
                },
                "ffmpeg_version": tool_version(ffmpeg, MontageError),
                "pieces": pieces,
                "output": {
                    "path": MONTAGE_NAME,
                    "sha256": sha256_file(path),
                    "probe": probe,
                    "duration_error_sec": round(error, 3),
                    "audio_video_drift_sec": None if drift is None else round(drift, 3),
                },
            }
        atomic_write_text(
            staging / "montage_manifest.json", json.dumps(payload, indent=1) + "\n"
        )
        atomic_write_text(staging / "README.md", _render_report(payload))
        os.replace(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination
