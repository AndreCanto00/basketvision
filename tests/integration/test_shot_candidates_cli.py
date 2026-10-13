from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from basketvision.annotation.schema import GroundTruthManifest
from basketvision.cli import main
from basketvision.video.metadata import inspect_video
from basketvision.video.sampling import read_frame_timeline

WIDTH, HEIGHT, FPS, SECONDS = 320, 240, 10, 62
HOOP = {"x1": 200, "y1": 40, "x2": 240, "y2": 80}  # rim width 40 px


def _ball_box(time_sec: float) -> list[float] | None:
    """A shot into the rim point (220, 50) at 20 s; elsewhere the ball is far."""
    if 19.0 <= time_sec <= 20.5:
        k = min(time_sec - 19.0, 1.0)  # 19 -> 20 s: from 4 widths left, 1 above
        x = 60 + 160 * k
        y = 10 + 40 * k + max(0.0, time_sec - 20.0) * 100  # then down the net
        return [x - 4, y - 4, x + 4, y + 4]
    if 30.0 <= time_sec <= 31.0:
        return None
    return [40.0, 200.0, 48.0, 208.0]


@pytest.fixture
def project(tmp_path: Path) -> dict[str, Path]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required")
    video = tmp_path / "game.mp4"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi",
            "-i", f"testsrc2=size={WIDTH}x{HEIGHT}:rate={FPS}:duration={SECONDS}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )  # fmt: skip
    report = inspect_video(video)
    source = {
        **report["source_video"],
        "frame_width_px": WIDTH,
        "frame_height_px": HEIGHT,
    }
    _, _, points = read_frame_timeline(video, ffprobe_executable="ffprobe")
    segment = {"id": "segment_01", "start_sec": 2.0, "end_sec": 62.0}
    points = [p for p in points if 2.0 <= p.source_time_sec <= 62.0]
    hoop_frames, ball_frames = [], []
    for p in points:
        hoop_frames.append(
            {
                "decode_index": p.decode_index,
                "source_time_sec": p.source_time_sec,
                "status": "propagated",
                "side": "right",
                "box": HOOP,
            }
        )
        box = _ball_box(p.source_time_sec)
        ball_frames.append(
            {
                "decode_index": p.decode_index,
                "source_time_sec": p.source_time_sec,
                "status": "missing" if box is None else "observed",
                "box": box,
                "track_id": None if box is None else 1,
            }
        )
    hoop = tmp_path / "hoop_track.json"
    hoop.write_text(
        json.dumps(
            {
                "inputs": {"source_video": source},
                "segment": segment,
                "frames": hoop_frames,
            }
        )
    )
    ball = tmp_path / "ball_tracks.json"
    model = {
        "model_key": "fake", "variant": "Fake", "revision": "1",
        "weights_sha256": "0" * 64, "device": "cpu",
    }  # fmt: skip
    ball.write_text(
        json.dumps(
            {
                "inputs": {"source_video": source, "model": model},
                "segment": segment,
                "frames": ball_frames,
            }
        )
    )
    ground_truth = tmp_path / "ground_truth.json"
    ground_truth.write_text(
        GroundTruthManifest.model_validate(
            {
                "selection_mode": "short_video_pilot",
                "source_video": {
                    k: report["source_video"][k] for k in ("id", "path", "duration_sec")
                },
                "segments": [{**segment, "difficulty": "easy"}],
                "annotations": [
                    {
                        "event_id": "event_0001",
                        "segment_id": "segment_01",
                        "label": "made",
                        "shot_release_sec": 19.0,
                        "rim_crossing_sec": 20.0,
                        "anchor_sec": 20.0,
                        "annotator": "tester",
                        "reviewed": True,
                        "observability": "evaluable",
                    }
                ],
                "segment_reviews": [
                    {
                        "segment_id": "segment_01",
                        "reviewer": "tester",
                        "completed": True,
                    }
                ],
            }
        ).model_dump_json()
    )
    return {"hoop": hoop, "ball": ball, "ground_truth": ground_truth}


def test_shots_candidates_cli(project: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "candidates"
    argv = [
        "shots", "candidates", "--hoop-track", str(project["hoop"]),
        "--ball-tracks", str(project["ball"]),
        "--ground-truth", str(project["ground_truth"]), "--out", str(out),
    ]  # fmt: skip

    assert main(argv) == 0

    payload = json.loads((out / "candidates.json").read_text())
    (candidate,) = payload["candidates"]
    assert 17.0 <= candidate["start_sec"] < 19.5 < 20.0 < candidate["end_sec"] <= 22.6
    assert "approach_from_above" in candidate["triggers"]
    assert candidate["clip"] == "clips/cand_0001.mp4"
    assert payload["ground_truth_match"]["events_covered"] == 1
    assert payload["inputs"]["ground_truth_sha256"]
    assert len(payload["frames"]) == 600  # 2.0-61.9 s at 10 fps
    report = (out / "report.md").read_text()
    assert "event_0001 | made" in report and "cand_0001" in report
    assert (out / "timeline.png").stat().st_size > 0
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames", "-of", "json",
            str(out / candidate["clip"]),
        ],
        check=True,
        capture_output=True,
        text=True,
    )  # fmt: skip
    frames = int(json.loads(probe.stdout)["streams"][0]["nb_read_frames"])
    expected = round((candidate["end_sec"] - candidate["start_sec"]) * FPS)
    assert abs(frames - expected) <= 1
    assert main(argv) == 2  # refuses to overwrite


def test_mismatched_inputs_are_refused(
    project: dict[str, Path], tmp_path: Path
) -> None:
    ball = json.loads(project["ball"].read_text())
    ball["segment"]["id"] = "segment_02"
    other = tmp_path / "other_ball.json"
    other.write_text(json.dumps(ball))
    argv = [
        "shots", "candidates", "--hoop-track", str(project["hoop"]),
        "--ball-tracks", str(other), "--out", str(tmp_path / "x"), "--no-clips",
    ]  # fmt: skip
    assert main(argv) == 2
    assert not (tmp_path / "x").exists()


def test_shots_classify_cli(project: dict[str, Path], tmp_path: Path) -> None:
    candidates = tmp_path / "candidates"
    first = [
        "shots", "candidates", "--hoop-track", str(project["hoop"]),
        "--ball-tracks", str(project["ball"]),
        "--ground-truth", str(project["ground_truth"]),
        "--out", str(candidates), "--no-clips",
    ]  # fmt: skip
    assert main(first) == 0
    out = tmp_path / "shots"
    argv = [
        "shots", "classify",
        "--candidates", str(candidates / "candidates.json"),
        "--hoop-track", str(project["hoop"]), "--ball-tracks", str(project["ball"]),
        "--ground-truth", str(project["ground_truth"]), "--out", str(out),
    ]  # fmt: skip
    assert main(argv) == 0

    payload = json.loads((out / "shots.json").read_text())
    (shot,) = payload["shots"]
    assert shot["decision"] == "made"
    assert shot["expected"] == "made" and shot["agrees"] is True
    assert 19.9 <= shot["rim_height_crossing_sec"] <= 20.05
    assert "not a probability" in payload["score_definition"]
    assert payload["summary"] == {
        "candidates": 1,
        "decisions": {"made": 1},
        "decided": 1,
        "agreeing": 1,
        "uncertain": 0,
        "events_without_candidate": [],
    }
    assert (out / shot["clip"]).stat().st_size > 0
    assert "| cand_0001 |" in (out / "report.md").read_text()
    assert main(argv) == 2  # refuses to overwrite

    # Tracks that differ from the ones the candidates were computed from.
    changed = tmp_path / "ball_changed.json"
    changed.write_text(project["ball"].read_text() + " ")
    argv[argv.index(str(project["ball"]))] = str(changed)
    argv[argv.index(str(out))] = str(tmp_path / "other")
    assert main(argv) == 2
    assert not (tmp_path / "other").exists()


def test_events_fuse_cli(project: dict[str, Path], tmp_path: Path) -> None:
    from basketvision.events.fusion import (
        DEFAULT_EVENT_FUSION_CONFIG,
        load_event_fusion_config,
    )
    from basketvision.events.schema import EventsManifest

    fusion = load_event_fusion_config(DEFAULT_EVENT_FUSION_CONFIG)

    candidates, shots, events = (tmp_path / n for n in ("cand", "shots", "events"))
    common = [
        "--hoop-track", str(project["hoop"]), "--ball-tracks", str(project["ball"]),
        "--ground-truth", str(project["ground_truth"]),
    ]  # fmt: skip
    assert (
        main(["shots", "candidates", *common, "--out", str(candidates), "--no-clips"])
        == 0
    )
    classify = [
        "shots", "classify", "--candidates", str(candidates / "candidates.json"),
        *common, "--out", str(shots), "--no-clips",
    ]  # fmt: skip
    assert main(classify) == 0
    argv = [
        "events",
        "fuse",
        "--shots",
        str(shots / "shots.json"),
        "--out",
        str(events),
    ]
    assert main(argv) == 0

    manifest = EventsManifest.model_validate_json((events / "events.json").read_text())
    (event,) = manifest.events
    assert event.id == "ev_0001" and event.status.value == "made"
    assert event.anchor_type.value == "observed_rim_crossing"
    assert event.rim_crossing_sec == event.anchor_sec
    assert 19.9 <= event.anchor_sec <= 20.05
    assert event.shot_release_sec is None
    assert (event.clip.start_sec, event.clip.end_sec) == (
        pytest.approx(event.anchor_sec - fusion.clip_pre_sec),
        pytest.approx(event.anchor_sec + fusion.clip_post_sec),
    )
    evidence = event.evidence[0]
    assert evidence.frame_refs and len(evidence.frame_refs) == len(
        evidence.ball_boxes_xyxy
    )
    assert {p.stage for p in event.provenance} >= {"ball_detector", "shot_rules"}
    assert len(manifest.run.inputs) == 4
    assert (events / "config_snapshot.yaml").read_text().startswith("# TASK 015")
    assert (
        json.loads((events / "discarded_candidates.json").read_text())["discarded"]
        == []
    )
    assert "| ev_0001 | made |" in (events / "report.md").read_text()
    assert main(argv) == 2  # refuses to overwrite

    # Debug overlay of the run: one video per segment, every native frame.
    debug = tmp_path / "debug"
    assert main(["export", "debug-video", "--events", str(events / "events.json"),
                 "--width", "160", "--out", str(debug)]) == 0  # fmt: skip
    debug_manifest = json.loads((debug / "debug_manifest.json").read_text())
    (video,) = debug_manifest["videos"]
    assert video["path"] == "debug_segment_01.mp4" and video["frames"] == 600
    assert (debug / video["path"]).stat().st_size > 0
    from basketvision.export.debug_video import chains, frame_annotations

    (chain,) = chains(manifest)
    annotations = frame_annotations(chain, manifest)
    at_anchor = [a for a in annotations if a["at_anchor"]]
    assert at_anchor and all(a["event"].id == "ev_0001" for a in at_anchor)
    assert all(abs(a["time_sec"] - event.anchor_sec) <= 0.15 for a in at_anchor)

    # An upstream file changed after classification: refuse to fuse.
    (candidates / "candidates.json").write_text(
        (candidates / "candidates.json").read_text() + " "
    )
    assert main(["events", "fuse", "--shots", str(shots / "shots.json"),
                 "--out", str(tmp_path / "again")]) == 2  # fmt: skip
    assert not (tmp_path / "again").exists()
