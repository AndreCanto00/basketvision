from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from basketvision.cli import main
from basketvision.events.schema import EventsManifest
from basketvision.export.clips import (
    ClipExportError,
    check_clip,
    clip_name,
    load_clips_config,
    overlaps,
)
from basketvision.video.metadata import inspect_video

CONFIG = load_clips_config("configs/clips.yaml")
DURATION = 30


def _video(tmp_path: Path, *, audio: bool) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required")
    path = tmp_path / ("with_audio.mp4" if audio else "silent.mp4")
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi",
        "-i", f"testsrc2=size=320x240:rate=25:duration={DURATION}",
    ]  # fmt: skip
    if audio:
        command += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={DURATION}"]
    command += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if audio:
        command += ["-c:a", "aac", "-shortest"]
    subprocess.run([*command, str(path)], check=True, capture_output=True, timeout=60)
    return path


def _event(event_id: str, status: str, anchor: float, duration: float) -> dict:
    made = status == "made"
    return {
        "id": event_id,
        "status": status,
        "segment_id": "segment_01",
        "candidate_id": "cand",
        "rim_crossing_sec": anchor if made else None,
        "anchor_sec": anchor,
        "anchor_type": "observed_rim_crossing"
        if made
        else "closest_observed_rim_approach",
        "event_score": None if status == "uncertain" else 0.8,
        "reasons": ["above_rim"],
        "evidence": [],
        "provenance": [{"stage": "test"}],
        "clip": {
            "start_sec": max(0.0, anchor - 8),
            "end_sec": min(duration, anchor + 4),
        },
        "review_reason": "lost at rim" if status == "uncertain" else None,
    }


def _events(tmp_path: Path, video: Path) -> Path:
    source = inspect_video(video)["source_video"]
    manifest = EventsManifest.model_validate(
        {
            "source_video": {k: source[k] for k in ("id", "path", "duration_sec")},
            "run": {
                "id": "run",
                "created_at_utc": "now",
                "config_snapshot": "c.yaml",
                "inputs": [{"path": "s.json", "sha256": "c" * 64}],
            },
            "events": [
                _event("ev_0001", "made", 3.0, source["duration_sec"]),  # start clipped
                _event("ev_0002", "missed", 10.0, source["duration_sec"]),
                _event("ev_0003", "uncertain", 13.0, source["duration_sec"]),
                _event("ev_0004", "made", 28.0, source["duration_sec"]),  # end clipped
            ],
        }
    )
    path = tmp_path / f"events_{video.stem}.json"
    path.write_text(manifest.model_dump_json())
    return path


@pytest.mark.parametrize("audio", [False, True])
def test_export_clips_layout_bounds_and_audio(tmp_path: Path, audio: bool) -> None:
    video = _video(tmp_path, audio=audio)
    events = _events(tmp_path, video)
    out = tmp_path / "clips"
    argv = ["export", "clips", "--events", str(events), "--out", str(out)]

    assert main(argv) == 0

    manifest = json.loads((out / "clips_manifest.json").read_text())
    clips = {c["event_id"]: c for c in manifest["clips"]}
    assert set(clips) == {"ev_0001", "ev_0003", "ev_0004"}  # missed not exported
    assert manifest["not_exported"][0]["event_id"] == "ev_0002"
    assert clips["ev_0001"]["path"].startswith("made/")
    assert clips["ev_0003"]["path"].startswith("review/")
    # Boundaries: clipped to the start and to the end of the source.
    assert clips["ev_0001"]["source_start_sec"] == 0.0
    assert clips["ev_0001"]["probe"]["duration_sec"] == pytest.approx(7.0, abs=0.1)
    assert clips["ev_0004"]["source_end_sec"] == pytest.approx(DURATION, abs=0.05)
    assert clips["ev_0004"]["probe"]["duration_sec"] == pytest.approx(10.0, abs=0.15)
    assert clips["ev_0003"]["probe"]["duration_sec"] == pytest.approx(12.0, abs=0.1)
    assert clips["ev_0003"]["anchor_offset_in_clip_sec"] == pytest.approx(8.0, abs=0.04)
    # Overlapping windows (ev_0001 0-7 s and ev_0003 5-17 s) are kept separate.
    assert clips["ev_0001"]["overlaps_with"] == ["ev_0003"]
    for clip in clips.values():
        assert (out / clip["path"]).is_file()
        assert clip["probe"]["video_codec"] == "h264"
        assert (clip["probe"]["width_px"], clip["probe"]["height_px"]) == (320, 240)
        if audio:
            assert clip["probe"]["audio_codec"] == "aac"
            assert abs(clip["checks"]["audio_video_drift_sec"]) <= 0.1
        else:
            assert clip["probe"]["audio_codec"] is None
    assert manifest["source_video"]["has_audio"] is audio
    assert main(argv) == 2  # refuses to overwrite


def test_missed_clips_only_on_debug_opt_in(tmp_path: Path) -> None:
    video = _video(tmp_path, audio=False)
    out = tmp_path / "clips"
    argv = [
        "export", "clips", "--events", str(_events(tmp_path, video)),
        "--include-missed", "--out", str(out),
    ]  # fmt: skip
    assert main(argv) == 0
    paths = [
        c["path"]
        for c in json.loads((out / "clips_manifest.json").read_text())["clips"]
    ]
    assert "debug_missed/ev_0002_missed_0010.000s.mp4" in paths


def test_wrong_video_is_refused(tmp_path: Path) -> None:
    video = _video(tmp_path, audio=False)
    events = _events(tmp_path, video)
    other = _video(tmp_path, audio=True)
    out = tmp_path / "clips"
    argv = ["export", "clips", "--events", str(events), "--video", str(other),
            "--out", str(out)]  # fmt: skip
    assert main(argv) == 2
    assert not out.exists() and not list(tmp_path.glob(".clips-*"))


def test_clip_checks_and_names() -> None:
    probe = {
        "duration_sec": 12.0, "video_codec": "h264", "width_px": 320,
        "height_px": 240, "video_duration_sec": 12.0, "audio_codec": None,
        "audio_duration_sec": None,
    }  # fmt: skip
    assert check_clip(probe, 12.0, (320, 240), False, CONFIG)["duration_error_sec"] == 0
    with pytest.raises(ClipExportError, match="lasts"):
        check_clip(probe, 11.0, (320, 240), False, CONFIG)
    with pytest.raises(ClipExportError, match="resolution"):
        check_clip(probe, 12.0, (640, 480), False, CONFIG)
    with pytest.raises(ClipExportError, match="AAC"):
        check_clip(probe, 12.0, (320, 240), True, CONFIG)
    drifting = probe | {"audio_codec": "aac", "audio_duration_sec": 11.5}
    with pytest.raises(ClipExportError, match="drift"):
        check_clip(drifting, 12.0, (320, 240), True, CONFIG)

    manifest = EventsManifest.model_validate(
        {
            "source_video": {"id": "v", "path": "v.mp4", "duration_sec": 100},
            "run": {
                "id": "r",
                "created_at_utc": "now",
                "config_snapshot": "c",
                "inputs": [{"path": "s", "sha256": "d" * 64}],
            },
            "events": [
                _event("ev_0001", "made", 19.52, 100),
                _event("ev_0002", "made", 40, 100),
            ],
        }
    )
    assert clip_name(manifest.events[0]) == "ev_0001_made_0019.520s.mp4"
    assert overlaps(manifest.events) == {"ev_0001": [], "ev_0002": []}
