from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from basketvision.cli import main
from basketvision.events.schema import EventsManifest
from basketvision.export.montage import merge_windows, place_pieces
from basketvision.video.decode import iter_frames
from basketvision.video.metadata import inspect_video
from basketvision.video.sampling import read_frame_timeline, read_presentation_times

DURATION = 40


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
    command += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "50"]
    if audio:
        command += ["-c:a", "aac", "-shortest"]
    subprocess.run([*command, str(path)], check=True, capture_output=True, timeout=60)
    return path


def _event(event_id: str, status: str, start: float, end: float) -> dict:
    made = status == "made"
    anchor = end - 2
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
        "clip": {"start_sec": start, "end_sec": end},
        "review_reason": "lost" if status == "uncertain" else None,
    }


def _events(tmp_path: Path, video: Path, events: list[dict]) -> Path:
    source = inspect_video(video)["source_video"]
    manifest = EventsManifest.model_validate(
        {
            "source_video": {k: source[k] for k in ("id", "path", "duration_sec")},
            "run": {
                "id": "run",
                "created_at_utc": "now",
                "config_snapshot": "c.yaml",
                "inputs": [{"path": "s.json", "sha256": "e" * 64}],
            },
            "events": events,
        }
    )
    path = tmp_path / f"events_{len(events)}_{video.stem}.json"
    path.write_text(manifest.model_dump_json())
    return path


EVENTS = [
    _event("ev_0001", "made", 2.0, 9.0),
    _event("ev_0002", "made", 6.0, 13.0),  # overlaps ev_0001: one piece 2-13 s
    _event("ev_0003", "uncertain", 15.0, 22.0),  # never in the montage
    _event("ev_0004", "missed", 20.0, 27.0),  # never in the montage
    _event("ev_0005", "made", 30.0, 37.0),
]


@pytest.mark.parametrize("audio", [False, True])
def test_montage_merges_overlaps_and_maps_time(tmp_path: Path, audio: bool) -> None:
    video = _video(tmp_path, audio=audio)
    out = tmp_path / "montage"
    argv = ["export", "montage", "--events", str(_events(tmp_path, video, EVENTS)),
            "--out", str(out)]  # fmt: skip

    assert main(argv) == 0

    manifest = json.loads((out / "montage_manifest.json").read_text())
    assert manifest["status"] == "generated"
    pieces = manifest["pieces"]
    assert [p["event_ids"] for p in pieces] == [["ev_0001", "ev_0002"], ["ev_0005"]]
    assert [(p["source_start_sec"], p["source_end_sec"]) for p in pieces] == [
        (2.0, 13.0),
        (30.0, 37.0),
    ]
    assert pieces[0]["output_start_sec"] == 0.0
    assert pieces[1]["output_start_sec"] == pytest.approx(11.0, abs=0.05)
    assert {e["event_id"] for e in manifest["excluded_events"]} == {
        "ev_0003",
        "ev_0004",
    }
    probe = manifest["output"]["probe"]
    assert probe["duration_sec"] == pytest.approx(18.0, abs=0.1)
    assert probe["video_codec"] == "h264"
    if audio:
        assert probe["audio_codec"] == "aac"
        assert abs(manifest["output"]["audio_video_drift_sec"]) <= 0.1
    else:
        assert probe["audio_codec"] is None

    # The montage frame at a piece's output start is the source frame at the
    # piece's first frame (testsrc2 shows a running clock).
    montage = out / "highlights.mp4"
    _, _, m_points = read_frame_timeline(montage, ffprobe_executable="ffprobe")
    _, _, s_points = read_frame_timeline(video, ffprobe_executable="ffprobe")
    for piece in pieces:
        m = min(
            m_points, key=lambda p: abs(p.source_time_sec - piece["output_start_sec"])
        )
        s = min(
            s_points,
            key=lambda p: abs(p.source_time_sec - piece["first_frame_source_sec"]),
        )
        ((_, mf),) = list(iter_frames(montage, [m], width_px=320, height_px=240))
        ((_, sf),) = list(iter_frames(video, [s], width_px=320, height_px=240))
        assert np.abs(mf.astype(int) - sf.astype(int)).mean() < 3.0
    assert main(argv) == 2  # refuses to overwrite


def test_no_made_event_gives_an_explicit_empty_result(tmp_path: Path) -> None:
    video = _video(tmp_path, audio=False)
    events = _events(tmp_path, video, [_event("ev_0001", "missed", 2.0, 9.0)])
    out = tmp_path / "montage"

    assert main(["export", "montage", "--events", str(events), "--out", str(out)]) == 0

    manifest = json.loads((out / "montage_manifest.json").read_text())
    assert manifest["status"] == "empty" and manifest["output"] is None
    assert not (out / "highlights.mp4").exists()
    assert "No made event" in (out / "README.md").read_text()


def test_merge_and_place_pieces() -> None:
    windows = [(10.0, 17.0, "b"), (0.0, 7.0, "a"), (17.0, 24.0, "c"), (30.0, 37.0, "d")]
    pieces = merge_windows(windows, merge_gap_sec=0.0)
    assert [p["event_ids"] for p in pieces] == [["a"], ["b", "c"], ["d"]]  # touching
    assert [p["event_ids"] for p in merge_windows(windows, 3.0)] == [
        ["a", "b", "c"],
        ["d"],
    ]
    times = [i * 0.04 for i in range(1000)]  # 25 fps
    placed = place_pieces(pieces, times, 40.0)
    assert placed[0]["duration_sec"] == pytest.approx(7.0)
    assert placed[1]["output_start_sec"] == pytest.approx(7.0)
    assert placed[2]["output_end_sec"] == pytest.approx(28.0)
    assert placed[1]["frames"] == 350


def test_presentation_times_match_the_decoded_timeline(tmp_path: Path) -> None:
    video = _video(tmp_path, audio=False)
    fast = read_presentation_times(video, ffprobe_executable="ffprobe")
    _, _, points = read_frame_timeline(video, ffprobe_executable="ffprobe")
    assert fast == pytest.approx([p.source_time_sec for p in points], abs=1e-9)
