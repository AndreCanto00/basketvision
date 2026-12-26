from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from basketvision.annotation.schema import GroundTruthManifest
from basketvision.cli import main
from basketvision.models.base import DetectorAdapter, RawDetection
from basketvision.models.registry import register_adapter, unregister_adapter
from basketvision.video.metadata import inspect_video

WIDTH, HEIGHT, FPS, FRAMES = 320, 240, 10, 60  # 6 s
WEIGHTS = b"fake-probe-weights"
REPO_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "player_probe.yaml"


class ConstantEncoder:
    """ReID encoder giving every box the same embedding."""

    def __init__(self, config) -> None:
        pass

    def embed(self, frame, boxes):
        return np.tile([1.0, 0.0], (len(boxes), 1))


class FakePlayerDetector(DetectorAdapter):
    """Two players, a referee and a number on the first player (crop pixels)."""

    def _predict_raw(self, frame: np.ndarray) -> list[RawDetection]:
        boxes = [
            ("player", 0.9, (20, 40, 80, 200)),
            ("player-in-possession", 0.6, (150, 50, 200, 190)),
            ("referee", 0.7, (230, 60, 270, 180)),
            ("number", 0.8, (40, 80, 60, 104)),
            ("number", 0.2, (300, 10, 310, 20)),  # below the counting floor
        ]
        return [
            RawDetection(class_id=i, class_name=name, confidence=conf,
                         x1=x1, y1=y1, x2=x2, y2=y2)
            for i, (name, conf, (x1, y1, x2, y2)) in enumerate(boxes)
        ]  # fmt: skip


@pytest.fixture
def project(tmp_path: Path):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required")
    rng = np.random.default_rng(3)
    frames = rng.integers(0, 255, size=(FRAMES, HEIGHT, WIDTH, 3), dtype=np.uint8)
    video = tmp_path / "game.mp4"
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
            "-i", "pipe:0", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
        ],
        input=frames.tobytes(), check=True, capture_output=True, timeout=120,
    )  # fmt: skip
    source = inspect_video(video)["source_video"]
    truth = tmp_path / "ground_truth.json"
    truth.write_text(
        GroundTruthManifest.model_validate(
            {
                "selection_mode": "short_video_pilot",
                "source_video": {k: source[k] for k in ("id", "path", "duration_sec")},
                "segments": [{"id": "s", "start_sec": 0.0, "end_sec": 5.9,
                              "difficulty": "easy"}],
                "annotations": [
                    {"event_id": "event_0001", "segment_id": "s", "label": "made",
                     "shot_release_sec": 3.0, "rim_crossing_sec": 4.0,
                     "anchor_sec": 4.0, "annotator": "t"}
                ],
            }
        ).model_dump_json()
    )  # fmt: skip
    cache = tmp_path / "cache"
    (cache / "fake" / "1").mkdir(parents=True)
    (cache / "fake" / "1" / "fake.pth").write_bytes(WEIGHTS)
    models = tmp_path / "models.yaml"
    models.write_text(
        json.dumps(
            {
                "schema_version": "1.0", "active_detector": "fake",
                "cache_dir": str(cache),
                "models": {"fake": {
                    "adapter": "fake_probe", "variant": "Fake", "revision": "1",
                    "approved": True,
                    "approval": {"decision": "D999", "date": "2026-10-13"},
                    "license": {"code": "MIT", "weights": "MIT",
                                "commercial_use": "permitted"},
                    "weights": {"filename": "fake.pth",
                                "url": "https://example.invalid/fake.pth",
                                "sha256": hashlib.sha256(WEIGHTS).hexdigest()},
                    "inference": {"device_priority": ["cpu"],
                                  "min_detection_confidence": 0.5,
                                  "classes": ["ball"]},
                }},
            }
        )
    )  # fmt: skip
    config = tmp_path / "player_probe.yaml"
    config.write_text(
        REPO_CONFIG.read_text()
        .replace("models_config: configs/models.yaml", f"models_config: {models}")
        .replace("model: basketball_rfdetr_v13", "model: fake")
        .replace("content_roi: {x1: 115, y1: 109, x2: 2089, y2: 1220}",
                 f"content_roi: {{x1: 0, y1: 0, x2: {WIDTH}, y2: {HEIGHT}}}")
        .replace("ground_truth: data/annotations/ground_truth.json",
                 f"ground_truth: {truth}")
    )  # fmt: skip
    register_adapter("fake_probe", lambda p, metadata, e: FakePlayerDetector(metadata))
    yield {"video": video, "config": config}
    unregister_adapter("fake_probe")


def test_players_probe_writes_statistics_and_sheets(project, tmp_path: Path) -> None:
    out = tmp_path / "probe"
    argv = [
        "players", "probe", "--input", str(project["video"]),
        "--config", str(project["config"]), "--device", "cpu", "--out", str(out),
    ]  # fmt: skip
    assert main(argv) == 0

    payload = json.loads((out / "player_probe.json").read_text())
    # The probe overrides the registry's classes and floor for this run.
    assert payload["model"]["classes"][-1] == "number"
    assert payload["model"]["min_detection_confidence"] == 0.15
    frames = payload["frames"]
    assert frames["whole_video_1fps"] == 6
    # Window [3 - 2, 4 + 1] s at 10 fps; 1 fps frames inside it count in both.
    assert 39 <= frames["shot_windows"] <= 41
    both = [r for r in payload["frame_records"] if len(r["sets"]) == 2]
    assert [r["source_time_sec"] for r in both] == pytest.approx([1, 2, 3, 4, 5])
    assert frames["total"] == frames["shot_windows"] + 6 - len(both)
    whole = payload["summary"]["whole_video_1fps"]
    assert whole["players_per_frame"]["histogram"] == {"2": 6}
    assert whole["referees_per_frame"]["histogram"] == {"1": 6}
    numbers = whole["numbers"]
    assert numbers["counted"] == 6 and numbers["height_px"]["p50"] == 24
    assert numbers["inside_a_player_box_share"] == 1.0
    assert numbers["players_with_a_number_share"] == 0.5
    assert whole["per_class"]["number"]["detections_above_floor"] == 12
    (shot,) = payload["shot_windows"]
    assert (
        shot["event_id"] == "event_0001" and shot["numbers_counted"] == shot["frames"]
    )
    assert payload["score_is_calibrated_probability"] is False
    assert "No box is verified" in payload["disclaimer"]

    sheets = payload["contact_sheets"]
    assert len(sheets["players.jpg"]) == 12  # 2 players x 6 frames < 48
    assert len(sheets["numbers_by_shot.jpg"]) == 8
    for name in ("players.jpg", "numbers.jpg", "numbers_by_shot.jpg"):
        with Image.open(out / name) as image:
            assert image.width == 1600
    report = (out / "report.md").read_text()
    assert "## shot_windows" in report and "| event_0001 | made |" in report

    assert main(argv) == 2  # never overwrites


def test_sample_crops_writes_crops_and_empty_labels(project, tmp_path: Path) -> None:
    probe = tmp_path / "probe"
    assert (
        main(
            ["players", "probe", "--input", str(project["video"]),
             "--config", str(project["config"]), "--device", "cpu",
             "--out", str(probe)]
        )
        == 0
    )  # fmt: skip
    labels = tmp_path / "annotations" / "team_crop_labels.json"
    argv = [
        "players", "sample-crops", "--probe", str(probe / "player_probe.json"),
        "--input", str(project["video"]), "--labels", str(labels), "--count", "8",
    ]  # fmt: skip
    assert main(argv) == 0

    saved = json.loads(labels.read_text())
    assert saved["sampling"]["per_set"] == {"whole_video_1fps": 4, "shot_windows": 4}
    assert {c["detector_class"] for c in saved["crops"]} <= {
        "player", "player-in-possession", "referee"
    }  # fmt: skip
    for crop in saved["crops"]:
        assert crop["label"] is None and crop["draft_label"] is None
        with Image.open(labels.parent / crop["image"]) as image:
            _, y1, _, y2 = crop["box_xyxy"]
            assert image.height >= y2 - y1
    assert main(argv) == 2  # never overwrites


def test_players_track_links_probe_detections(project, tmp_path: Path) -> None:
    probe = tmp_path / "probe"
    assert (
        main(
            ["players", "probe", "--input", str(project["video"]),
             "--config", str(project["config"]), "--device", "cpu",
             "--out", str(probe)]
        )
        == 0
    )  # fmt: skip
    config = tmp_path / "player_tracking.yaml"
    config.write_text(
        (REPO_CONFIG.parent / "player_tracking.yaml")
        .read_text()
        .replace(
            "content_roi: {x1: 115, y1: 109, x2: 2089, y2: 1220}",
            f"content_roi: {{x1: 0, y1: 0, x2: {WIDTH}, y2: {HEIGHT}}}",
        )
        .replace("width_px: 1280", "width_px: 320")
    )
    out = tmp_path / "tracks"
    argv = [
        "players", "track", "--probe", str(probe / "player_probe.json"),
        "--input", str(project["video"]), "--config", str(config), "--out", str(out),
    ]  # fmt: skip
    assert main(argv) == 0

    payload = json.loads((out / "player_tracks.json").read_text())
    assert payload["tracker"]["name"].startswith("basketvision appearance")
    (window,) = payload["windows"]
    # Two static players and one referee; the number box is not tracked.
    assert (window["player_tracks"], window["referee_tracks"]) == (2, 1)
    assert window["possible_id_switches"] == [] and window["duplicate_frames"] == 0
    referee = next(t for t in payload["tracks"] if t["majority_class"] == "referee")
    assert referee["class_votes"] == {"referee": referee["observations"]}
    assert all(t["missing_frames"] == 0 for t in payload["tracks"])
    assert (out / "player_tracks.mp4").stat().st_size > 0
    assert "| event_0001 |" in (out / "report.md").read_text()
    assert main(argv) == 2  # never overwrites


class FakeReader:
    """Reads "7" on every box (the fake detector's number box has no digits)."""

    def __init__(self, config) -> None:
        self.calls = 0

    def read(self, crop_rgb, variant, jersey="light"):
        from basketvision.players.numbers import Reading

        self.calls += 1
        return Reading("7", 0.9, "7")


def test_sample_number_crops_and_read_numbers(
    project, tmp_path: Path, monkeypatch
) -> None:
    probe = tmp_path / "probe"
    assert (
        main(
            ["players", "probe", "--input", str(project["video"]),
             "--config", str(project["config"]), "--device", "cpu",
             "--out", str(probe)]
        )
        == 0
    )  # fmt: skip
    labels = tmp_path / "annotations" / "number_crop_labels.json"
    argv = [
        "players", "sample-number-crops", "--probe", str(probe / "player_probe.json"),
        "--input", str(project["video"]), "--labels", str(labels), "--count", "6",
    ]  # fmt: skip
    assert main(argv) == 0
    saved = json.loads(labels.read_text())
    assert saved["sampling"]["classes"] == ["number"]
    assert saved["crops"][0]["crop_id"] == "num_0001"
    assert all(c["detector_class"] == "number" for c in saved["crops"])
    assert main(argv) == 2  # never overwrites

    # The user labels the crops: half "7", half "1".
    for index, crop in enumerate(saved["crops"]):
        crop |= {"label": "7" if index % 2 else "1", "annotator": "u", "reviewed": True}
    labels.write_text(json.dumps(saved))
    config = tmp_path / "player_tracking.yaml"
    config.write_text(
        (REPO_CONFIG.parent / "player_tracking.yaml")
        .read_text()
        .replace(
            "content_roi: {x1: 115, y1: 109, x2: 2089, y2: 1220}",
            f"content_roi: {{x1: 0, y1: 0, x2: {WIDTH}, y2: {HEIGHT}}}",
        )
    )
    tracks = tmp_path / "tracks"
    assert (
        main(
            ["players", "track", "--probe", str(probe / "player_probe.json"),
             "--input", str(project["video"]), "--config", str(config),
             "--no-video", "--out", str(tracks)]
        )
        == 0
    )  # fmt: skip

    import basketvision.players.numbers_run as numbers_run

    monkeypatch.setattr(numbers_run, "make_reader", FakeReader)
    out = tmp_path / "reading"
    argv = [
        "players", "read-numbers", "--probe", str(probe / "player_probe.json"),
        "--labels", str(labels), "--tracks", str(tracks / "player_tracks.json"),
        "--input", str(project["video"]), "--out", str(out),
    ]  # fmt: skip
    assert main(argv) == 0
    payload = json.loads((out / "number_reading.json").read_text())
    gray = payload["metrics"]["gray"]
    operating = gray["open"]["operating"]
    assert (operating["legible"], operating["correct"], operating["wrong"]) == (6, 3, 3)
    assert gray["open"]["confusions"] == [{"label": "1", "read": "7", "count": 3}]
    # The noise frames are mid-grey: every box is the light jersey, whose
    # oracle set holds the two labelled numbers.
    assert payload["oracle_numbers_by_jersey"] == {"light": ["1", "7"]}
    assert gray["labels_by_jersey"]["operating"]["correct"] == 3
    temporal = gray["open"]["temporal"]
    # Window crops sit on player 1's track, whose number box is read in every
    # frame within +-0.5 s: the vote agrees with the single reading.
    assert temporal["with_track"] == temporal["window_crops"] > 0
    assert temporal["vote"]["correct"] == temporal["single"]["correct"]
    assert payload["errors_sheet"] and (out / "errors.jpg").stat().st_size > 0
    assert "## `gray` / `open`" in (out / "report.md").read_text()
    assert main(argv) == 2  # never overwrites


def test_whole_video_detection_tracking_and_enrolment(
    project, tmp_path: Path, monkeypatch
) -> None:
    config = tmp_path / "player_detections.yaml"
    config.write_text(
        project["config"]
        .read_text()
        .replace(
            "shot_window_post_anchor_sec: 1.0",
            "shot_window_post_anchor_sec: 1.0\n  all_frames: true",
        )
    )
    probe = tmp_path / "probe"
    assert (
        main(
            ["players", "probe", "--input", str(project["video"]),
             "--config", str(config), "--device", "cpu", "--out", str(probe)]
        )
        == 0
    )  # fmt: skip
    payload = json.loads((probe / "player_probe.json").read_text())
    assert payload["frames"]["all_frames"] == FRAMES == payload["frames"]["total"]
    # The 1 fps and shot-window sets are unchanged by all_frames.
    assert payload["frames"]["whole_video_1fps"] == 6

    tracking = tmp_path / "player_tracking.yaml"
    tracking.write_text(
        (REPO_CONFIG.parent / "player_tracking.yaml")
        .read_text()
        .replace(
            "content_roi: {x1: 115, y1: 109, x2: 2089, y2: 1220}",
            f"content_roi: {{x1: 0, y1: 0, x2: {WIDTH}, y2: {HEIGHT}}}",
        )
    )
    tracks = tmp_path / "tracks"
    assert (
        main(
            ["players", "track", "--probe", str(probe / "player_probe.json"),
             "--input", str(project["video"]), "--config", str(tracking),
             "--whole-video", "--no-video", "--out", str(tracks)]
        )
        == 0
    )  # fmt: skip
    tracked = json.loads((tracks / "player_tracks.json").read_text())
    (window,) = tracked["windows"]
    assert window["event_id"] == "whole_video" and window["frames"] == FRAMES
    assert all(t["event_id"] == "whole_video" for t in tracked["tracks"])

    import basketvision.players.identity_run as identity_run

    monkeypatch.setattr(identity_run, "make_reader", FakeReader)
    identity = tmp_path / "player_identity.yaml"
    identity.write_text(
        (REPO_CONFIG.parent / "player_identity.yaml")
        .read_text()
        .replace(
            "number_reading_config: configs/number_reading.yaml",
            f"number_reading_config: {REPO_CONFIG.parent / 'number_reading.yaml'}",
        )
    )
    out = tmp_path / "enrolment"
    argv = [
        "players", "enrol", "--probe", str(probe / "player_probe.json"),
        "--tracks", str(tracks / "player_tracks.json"),
        "--input", str(project["video"]), "--config", str(identity),
        "--out", str(out),
    ]  # fmt: skip
    assert main(argv) == 0
    enrolment = json.loads((out / "enrolment.json").read_text())
    assert enrolment["fragments"] == 3 and len(enrolment["clusters"]) == 2
    assert enrolment["referee_fragments"] == 1
    # Only the first player has a number box (0.8): one fragment reads "7"
    # in every frame.
    numbers = [n for rows in enrolment["numbers_by_jersey"].values() for n in rows]
    assert [(n["number"], n["fragments"], n["proposed"]) for n in numbers] == [
        ("7", 1, True)
    ]
    fragments = json.loads((out / "fragments.json").read_text())["fragments"]
    assert sum(len(f["readings"]) for f in fragments) == FRAMES
    for name in ("report.md", "clusters.jpg", "numbers.jpg"):
        assert (out / name).stat().st_size > 0
    assert main(argv) == 2  # never overwrites
    _identify(project, tmp_path, probe, tracks, out, identity)
    _track_identities(project, tmp_path, probe, tracking, out, monkeypatch)


def _track_identities(project, tmp_path: Path, probe: Path, tracking: Path,
                      enrolment: Path, monkeypatch) -> None:  # fmt: skip
    import basketvision.players.identity_track_run as track_run

    monkeypatch.setattr(track_run, "make_reader", FakeReader)
    monkeypatch.setattr(track_run, "make_encoder", ConstantEncoder)
    config = tmp_path / "identity_tracking.yaml"
    config.write_text(
        (REPO_CONFIG.parent / "identity_tracking.yaml")
        .read_text()
        .replace("tracking_config: configs/player_tracking.yaml",
                 f"tracking_config: {tracking}")
        .replace("number_reading_config: configs/number_reading.yaml",
                 f"number_reading_config: {REPO_CONFIG.parent / 'number_reading.yaml'}")
    )  # fmt: skip
    features = tmp_path / "features"
    argv = [
        "players", "identity-features", "--probe", str(probe / "player_probe.json"),
        "--input", str(project["video"]), "--config", str(config),
        "--out", str(features),
    ]  # fmt: skip
    assert main(argv) == 0
    assert main(argv) == 2  # never overwrites
    payload = json.loads((features / "features.json").read_text())
    assert len(payload["frames"]) == FRAMES
    # Only the first player holds the number box: one reading per frame.
    assert payload["number_boxes_read"] == FRAMES
    detections = [d for f in payload["frames"] for d in f["detections"]]
    assert [d["embedding_row"] for d in detections] == list(range(len(detections)))
    assert np.load(features / "embeddings.npy").shape == (len(detections), 2)
    out = tmp_path / "tracked_identities"
    argv = [
        "players", "track-identities", "--features", str(features),
        "--enrolment", str(enrolment),
        "--player-list", str(tmp_path / "player_list.json"),
        "--crop-labels", str(tmp_path / "identity_crop_labels.json"),
        "--ground-truth", str(next(tmp_path.glob("ground_truth.json"))),
        "--input", str(project["video"]), "--config", str(config),
        "--no-video", "--out", str(out),
    ]  # fmt: skip
    assert main(argv) == 0
    result = json.loads((out / "identities.json").read_text())
    assert [r["label"] for r in result["identities"]] == ["team_a#7"]
    statuses = {s["status"] for s in result["segments"] if s["label"] == "team_a#7"}
    assert statuses <= {"confirmed", "carried"} and "confirmed" in statuses
    check = result["crop_check"]
    assert check["number"]["correct"] >= 1 and check["number"].get("wrong", 0) == 0
    points = json.loads((out / "tracked_points.json").read_text())
    numbered = [t for t in points["tracks"] if t["spans"]]
    assert numbered and numbered[0]["spans"][0]["number"] == "7"
    assert len(numbered[0]["points"][0]) == len(points["point_fields"])
    assert (out / "report.md").stat().st_size > 0


def _identify(project, tmp_path: Path, probe: Path, tracks: Path, enrolment: Path,
              config: Path) -> None:  # fmt: skip
    from basketvision.annotation.player_list import (
        ListedTeam,
        PlayerList,
        save_player_list,
    )
    from basketvision.annotation.schema import SourceVideo
    from basketvision.utils.files import sha256_file

    source = inspect_video(project["video"])["source_video"]
    players = save_player_list(
        PlayerList(
            source_video=SourceVideo(
                id=source["id"], path=source["path"],
                duration_sec=source["duration_sec"],
            ),
            enrolment_path=str(enrolment / "enrolment.json"),
            enrolment_sha256=sha256_file(enrolment / "enrolment.json"),
            enrolment_span_sec=(0.0, 3.0),
            teams=[
                ListedTeam(team_id="team_a", cluster=0, jersey="light", numbers=["7"]),
                ListedTeam(team_id="team_b", cluster=1, jersey="dark", numbers=["8"]),
            ],
            confirmed_by="test",
            confirmed_on="2026-10-14",
        ),
        tmp_path / "player_list.json",
    )  # fmt: skip
    labels = tmp_path / "identity_crop_labels.json"
    assert (
        main(
            ["players", "sample-identity-crops", "--probe",
             str(probe / "player_probe.json"), "--input", str(project["video"]),
             "--labels", str(labels), "--start", "3", "--end", "6", "--count", "6"]
        )
        == 0
    )  # fmt: skip
    saved = json.loads(labels.read_text())
    assert all(c["sample_set"] == "all_frames" for c in saved["crops"])
    hidden_once = False
    for crop in saved["crops"]:
        # The fake player 1 box is (20, 40, 80, 200) and carries the number.
        first = crop["box_xyxy"] == [20, 40, 80, 200]
        label = (
            "team_a#7"
            if first
            else "referee"
            if crop["detector_class"] == "referee"
            else "team_a#?"
        )
        if first and not hidden_once:
            # The number is hidden in this crop: the fragment still carries it.
            label, hidden_once = "team_a#?", True
        crop |= {"label": label, "annotator": "u", "reviewed": True}
    labels.write_text(json.dumps(saved))
    truth = next(tmp_path.glob("ground_truth.json"))
    out = tmp_path / "identities"
    argv = [
        "players", "identify", "--enrolment", str(enrolment),
        "--tracks", str(tracks / "player_tracks.json"),
        "--player-list", str(players), "--crop-labels", str(labels),
        "--ground-truth", str(truth), "--input", str(project["video"]),
        "--config", str(config), "--out", str(out),
    ]  # fmt: skip
    assert main(argv) == 0
    payload = json.loads((out / "identities.json").read_text())
    assert [r["label"] for r in payload["identities"]] == ["team_a#7"]
    assert payload["segment_status"]["referee"] == 1
    check = payload["crop_check"]
    numbered = [r for r in check["rows"] if r["label"] == "team_a#7"]
    assert numbered and all(r["predicted"] == "team_a#7" for r in numbered)
    assert check["number"]["correct"] == len(numbered)
    assert check["hidden_number_crops_given_a_number_by_label"] == {
        "team_a#? -> team_a#7": 1
    }
    # The annotated shot has no shooter in this fixture.
    assert payload["shooter_check"]["shots"] == []
    assert (out / "identities.mp4").stat().st_size > 0
    assert main(argv) == 2  # never overwrites
