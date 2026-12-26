"""Whole-video features and tracking with the number in the loop (D040).

``players identity-features`` decodes every frame of a whole-video probe
once and stores, per detection kept for tracking (classes and NMS of the
tracking config), its torso colour histogram and the reading of the number
box inside it (only a box inside exactly one player box), plus the camera
offset per frame. ``players track-identities`` runs ``IdentityTracker`` on
those features with the user-confirmed player list and measures the result
like ``players identify`` (identity crops, annotated shooters).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np

from basketvision.annotation.player_list import load_player_list
from basketvision.annotation.schema import SourceVideo
from basketvision.errors import BasketVisionError
from basketvision.players.appearance import torso_histogram
from basketvision.players.identity import Segment
from basketvision.players.identity_assign import (
    crop_check,
    render_identity_report,
    shooter_check,
    write_identity_overlay,
)
from basketvision.players.identity_tracker import (
    IdentityTracker,
    NumberRead,
    candidate_numbers,
    clear_identity,
    colour_team,
    load_identity_tracking_config,
    point_identities,
)
from basketvision.players.numbers import (
    crop_box,
    jersey_of,
    load_number_reading_config,
    make_reader,
)
from basketvision.players.probe import ALL_FRAMES, intersection_over_smaller
from basketvision.players.reid import join_appearance, make_encoder
from basketvision.players.tracking import (
    cumulative_offsets,
    load_player_tracking_config,
    suppress_duplicates,
)
from basketvision.tracking.camera_motion import CameraMotionEstimator
from basketvision.utils.files import sha256_file
from basketvision.video.decode import iter_frames
from basketvision.video.metadata import inspect_video
from basketvision.video.sampling import read_frame_timeline

DISCLAIMER = (
    "Identities are team + jersey number from a user-confirmed player list, "
    "followed by a tracker that reads the number only when it is clearly "
    "visible and re-checks it every few frames (D040). The crop measurement "
    "covers crops whose number is visible in the crop. Small samples are "
    "anecdotes."
)


class IdentityTrackingError(BasketVisionError):
    """Raised when identity tracking cannot run."""


def _staged(destination: Path) -> Path:
    if destination.exists():
        raise IdentityTrackingError(f"Refusing to overwrite '{destination}'.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    return Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )


def run_identity_features(
    config_path: str | Path,
    probe_path: str | Path,
    source_path: str | Path,
    out: str | Path,
    *,
    progress: Callable[[str], None] | None = None,
) -> Path:
    started = time.perf_counter()
    destination = Path(out)
    if destination.exists():
        raise IdentityTrackingError(f"Refusing to overwrite '{destination}'.")
    say = progress or (lambda _: None)
    config = load_identity_tracking_config(config_path)
    tracking = load_player_tracking_config(config.tracking_config)
    reading = load_number_reading_config(config.number_reading_config)
    source = Path(source_path)
    report = inspect_video(source)
    info = report["source_video"]
    probe_file = Path(probe_path)
    probe = json.loads(probe_file.read_text(encoding="utf-8"))
    records = _detection_records(probe, info["id"])
    width = int(report["probe"]["video_stream"]["width_px"])
    height = int(report["probe"]["video_stream"]["height_px"])
    roi = tracking.camera.content_roi
    if roi.x2 > width or roi.y2 > height:
        raise IdentityTrackingError(f"content_roi exceeds the {width}x{height} frame.")
    _, _, timeline = read_frame_timeline(source, ffprobe_executable="ffprobe")
    by_index = {p.decode_index: p for p in timeline}
    by_record = {r["decode_index"]: r for r in records}
    points = [by_index[r["decode_index"]] for r in records]
    reader = make_reader(reading.recognizer)
    encoder = None if config.reid is None else make_encoder(config.reid)
    estimator = CameraMotionEstimator(roi, tracking.camera.downscale)
    features = config.features
    appearance = tracking.appearance
    histograms: list[np.ndarray] = []
    embeddings: list[np.ndarray] = []
    embedded = 0
    frames: dict[int, dict[str, Any]] = {}
    shifts: dict[int, tuple[tuple[float, float] | None, float | None]] = {}
    reads = 0
    for done, (point, frame) in enumerate(
        iter_frames(source, points, width_px=width, height_px=height), start=1
    ):
        detections = by_record[point.decode_index]["detections"]
        kept = suppress_duplicates(
            [
                d
                for d in detections
                if d["class_name"] in tracking.detections.classes
                and d["detection_confidence"] >= tracking.detections.min_confidence
            ],
            tracking.detections.nms_iou,
        )
        numbers = [
            d
            for d in detections
            if d["class_name"] == "number"
            and d["detection_confidence"] >= features.min_number_detection_confidence
        ]
        owners: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for number in numbers:
            inside = [
                i
                for i, d in enumerate(kept)
                if intersection_over_smaller(number["bbox_xyxy"], d["bbox_xyxy"])
                >= features.min_player_ios
            ]
            if len(inside) == 1:
                owners[inside[0]].append(number)
        first_embedding = embedded
        if encoder is not None and kept:
            embeddings.append(
                encoder.embed(frame, [d["bbox_xyxy"] for d in kept]).astype(np.float16)
            )
            embedded += len(kept)
        rows = []
        for i, detection in enumerate(kept):
            histogram = torso_histogram(
                frame, detection["bbox_xyxy"], appearance.torso, appearance.bins
            )
            row: dict[str, Any] = {
                "bbox_xyxy": [int(v) for v in detection["bbox_xyxy"]],
                "class_name": detection["class_name"],
                "detection_confidence": detection["detection_confidence"],
                "suppressed_classes": detection["suppressed_classes"],
                "appearance_row": None,
                "embedding_row": None if encoder is None else first_embedding + i,
                "number": None,
            }
            if histogram is not None:
                row["appearance_row"] = len(histograms)
                histograms.append(histogram)
            if owners.get(i):
                top = max(owners[i], key=lambda d: d["detection_confidence"])
                crop = crop_box(frame, top["bbox_xyxy"], reading.margin)
                if crop is not None:
                    read = reader.read(crop, features.variant)
                    reads += 1
                    _, y1, _, y2 = top["bbox_xyxy"]
                    row["number"] = {
                        "box_xyxy": [int(v) for v in top["bbox_xyxy"]],
                        "text": read.text,
                        "ocr_confidence": round(read.confidence, 4),
                        "detection_confidence": top["detection_confidence"],
                        "height_px": int(y2 - y1),
                        "jersey": jersey_of(frame, top["bbox_xyxy"], reading.jersey),
                    }
            rows.append(row)
        shift = estimator.update(frame)
        shifts[point.decode_index] = (
            (None, None)
            if shift is None
            else ((shift.dx_px, shift.dy_px), shift.response)
        )
        frames[point.decode_index] = {
            "decode_index": point.decode_index,
            "source_time_sec": point.source_time_sec,
            "detections": rows,
        }
        if done % 500 == 0:
            say(f"{done}/{len(points)} frames")
    ordered = [frames[r["decode_index"]] for r in records]
    offsets, reliable = cumulative_offsets(
        [shifts[f["decode_index"]] for f in ordered], tracking.camera
    )
    for row, offset, ok in zip(ordered, offsets, reliable, strict=True):
        row["camera_offset_px"] = [round(offset[0], 2), round(offset[1], 2)]
        row["camera_reliable"] = ok
    staging = _staged(destination)
    try:
        np.save(
            staging / "appearances.npy",
            np.array(histograms, dtype=np.float32).reshape(
                -1, int(np.prod(appearance.bins))
            ),
        )
        if embeddings:
            np.save(staging / "embeddings.npy", np.concatenate(embeddings))
        payload = {
            "schema_version": "1.0",
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "config_path": Path(config_path).as_posix(),
            "config": config.model_dump(mode="json"),
            "tracking_config": tracking.model_dump(mode="json"),
            "inputs": {
                "source_video": info,
                "probe_path": probe_file.as_posix(),
                "probe_sha256": sha256_file(probe_file),
            },
            "recognizer": reading.recognizer.model_dump(mode="json"),
            "number_boxes_read": reads,
            "frames": ordered,
            "wall_sec": round(time.perf_counter() - started, 1),
        }
        (staging / "features.json").write_text(json.dumps(payload) + "\n", "utf-8")
        os.replace(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination / "features.json"


def _detection_records(payload: dict[str, Any], video_id: str) -> list[dict[str, Any]]:
    """Per-frame detections of a whole-video probe (``all_frames``) or of the
    pipeline's ``segment_detections.json`` (every frame of a segment)."""
    if "frame_records" in payload:
        if payload["inputs"]["source_video"]["id"] != video_id:
            raise IdentityTrackingError("The probe belongs to a different video.")
        records = [r for r in payload["frame_records"] if ALL_FRAMES in r["sets"]]
        if not records:
            raise IdentityTrackingError("The probe was not run with all_frames.")
    else:
        if payload["input"]["source_video"]["id"] != video_id:
            raise IdentityTrackingError("The detections belong to a different video.")
        records = payload["frames"]
        if "number" not in payload["model"].get("classes", ["number"]):
            raise IdentityTrackingError(
                "The detections keep no `number` class (D043): extend the "
                "detector's classes and detect again."
            )
    return sorted(records, key=lambda r: r["source_time_sec"])


def _read(row: dict[str, Any] | None) -> NumberRead | None:
    if row is None:
        return None
    return NumberRead(
        text=row["text"],
        ocr_confidence=row["ocr_confidence"],
        detection_confidence=row["detection_confidence"],
        height_px=row["height_px"],
        jersey=row["jersey"],
    )


def run_identity_tracking(
    config_path: str | Path,
    features_dir: str | Path,
    enrolment_dir: str | Path,
    player_list_path: str | Path,
    source_path: str | Path,
    out: str | Path,
    *,
    crop_labels: str | Path | None = None,
    ground_truth: str | Path | None = None,
    video: bool = True,
    overlay_width_px: int = 1280,
    progress: Callable[[str], None] | None = None,
) -> Path:
    started = time.perf_counter()
    destination = Path(out)
    if destination.exists():
        raise IdentityTrackingError(f"Refusing to overwrite '{destination}'.")
    say = progress or (lambda _: None)
    config = load_identity_tracking_config(config_path)
    tracking = load_player_tracking_config(config.tracking_config)
    source = Path(source_path)
    report = inspect_video(source)
    info = report["source_video"]
    source_video = SourceVideo(
        id=info["id"], path=info["path"], duration_sec=info["duration_sec"]
    )
    features_file = Path(features_dir) / "features.json"
    features = json.loads(features_file.read_text(encoding="utf-8"))
    if features["inputs"]["source_video"]["id"] != info["id"]:
        raise IdentityTrackingError("The features belong to a different video.")
    histograms = np.load(Path(features_dir) / "appearances.npy")
    embeddings = None
    if config.reid is not None:
        used = (features["config"].get("reid") or {}).get("encoder")
        if used != config.reid.encoder:
            raise IdentityTrackingError(
                f"The features have embeddings of '{used}', the configuration asks "
                f"for '{config.reid.encoder}': run identity-features again, or remove "
                "the `reid` block to track with the jersey colour alone."
            )
        embeddings_file = Path(features_dir) / "embeddings.npy"
        if embeddings_file.exists():  # absent when the video has no player box
            embeddings = np.load(embeddings_file).astype(np.float32)
    enrolment_path = Path(enrolment_dir) / "enrolment.json"
    enrolment = json.loads(enrolment_path.read_text(encoding="utf-8"))
    players = load_player_list(player_list_path, source_video)
    if players.enrolment_sha256 != sha256_file(enrolment_path):
        raise IdentityTrackingError(
            "The player list confirms a different enrolment.json."
        )
    centroids = np.array(enrolment["centroids"], dtype=float)
    team_of_cluster = {t.cluster: t.team_id for t in players.teams}
    team_of_jersey = {t.jersey: t.team_id for t in players.teams}
    listed = {t.team_id: set(t.numbers) for t in players.teams}
    frames = features["frames"]
    all_reads = [
        r
        for f in frames
        for d in f["detections"]
        if (r := _read(d["number"])) is not None
    ]
    candidates = candidate_numbers(all_reads, config, team_of_jersey, listed)
    allowed = {t: listed[t] | candidates.get(t, set()) for t in listed}
    tracker = _track(frames, histograms, embeddings, config, tracking, allowed,
                     team_of_jersey, centroids, team_of_cluster)  # fmt: skip
    # New players: candidates confirmed by enough tracks of a first pass.
    confirmed_by: Counter[tuple[str, str]] = Counter(
        identity
        for track in tracker.results()
        for identity in {s.identity for s in track.state.spans}
    )
    added = {
        t: {n for n in numbers if confirmed_by[(t, n)] >= config.new_players.min_tracks}
        for t, numbers in candidates.items()
    }
    added = {t: n for t, n in added.items() if n}
    if added != candidates:
        allowed = {t: listed[t] | added.get(t, set()) for t in listed}
        tracker = _track(frames, histograms, embeddings, config, tracking, allowed,
                         team_of_jersey, centroids, team_of_cluster)  # fmt: skip
    clear_reads = tracker.clear_reads
    say(f"tracked {len(frames)} frames")

    segments: list[Segment] = []
    labelled_points: dict[int, list[tuple[list[int], Segment]]] = defaultdict(list)
    point_status: Counter[str] = Counter()
    gate = config.association.team_gate
    switched = 0
    tracked: list[dict[str, Any]] = []
    for track in tracker.results():
        state = track.state
        assert state is not None
        if any(s.end_reason == "switch" for s in state.spans):
            switched += 1
        pairs = sorted(track.detections)
        rows = [(frames[f], frames[f]["detections"][d]) for f, d in pairs]
        votes = Counter(
            name
            for _, d in rows
            for name in [d["class_name"], *d["suppressed_classes"]]
        )
        referee = votes.get("referee", 0) > sum(votes.values()) - votes.get(
            "referee", 0
        )
        total = sum(track.colour_votes.values())
        colour = None
        if total >= gate.min_votes:
            best, count = track.colour_votes.most_common(1)[0]
            colour = best if count / total >= gate.min_share else None
        labels = point_identities(
            [f for f, _ in pairs], state, config.checks.max_carry_frames
        )
        keyed = []
        for (frame, detection), (identity, status) in zip(rows, labels, strict=True):
            if identity is not None:
                key = (identity[0], identity[1], status)
            elif referee:
                key = ("referee", None, "referee")
            elif colour is None:
                key = (None, None, "no_team")
            else:
                key = (colour, None, status)
            keyed.append((key, frame, detection))
        tracked.append(
            {
                "track_id": track.local_id,
                "referee": referee,
                "colour_team": colour,
                "spans": [
                    {
                        "start_sec": frames[s.start]["source_time_sec"],
                        "end_sec": frames[s.end]["source_time_sec"],
                        "team_id": s.identity[0],
                        "number": s.identity[1],
                        "end_reason": s.end_reason,
                        "closed_sec": None
                        if s.closed is None
                        else frames[s.closed]["source_time_sec"],
                    }
                    for s in state.spans
                ],
                "points": [
                    [
                        frame["decode_index"],
                        frame["source_time_sec"],
                        detection["bbox_xyxy"],
                        detection["class_name"],
                        detection["detection_confidence"],
                        key[0],
                        key[1],
                        key[2],
                    ]
                    for key, frame, detection in keyed
                ],
            }
        )
        for key, group in groupby(keyed, key=lambda k: k[0]):
            items = list(group)
            team_id, number, status = key
            checks = [
                i for f, i in state.history
                if items[0][1]["decode_index"] <= frames[f]["decode_index"]
                <= items[-1][1]["decode_index"]
            ]  # fmt: skip
            segment = Segment(
                track.local_id,
                items[0][1]["source_time_sec"],
                items[-1][1]["source_time_sec"],
                team_id,
                number,
                sum(1 for i in checks if number is not None and i == (team_id, number)),
                len(checks),
                status,
            )
            segments.append(segment)
            for _, frame, detection in items:
                point_status[status] += 1
                labelled_points[frame["decode_index"]].append(
                    (detection["bbox_xyxy"], segment)
                )

    crop_result = None
    if crop_labels is not None:
        crop_result = crop_check(
            Path(crop_labels), source_video, labelled_points, allowed
        )
    shooter_result = None
    if ground_truth is not None:
        shooter_result = shooter_check(
            Path(ground_truth), source_video, segments, players.enrolment_span_sec
        )
    staging = _staged(destination)
    try:
        if video:
            write_identity_overlay(
                staging / "identities.mp4", source, report, labelled_points,
                overlay_width_px, tracker.readings,
            )  # fmt: skip
        identities: dict[str, dict[str, Any]] = {}
        for s in segments:
            if s.number is not None and s.team_id is not None:
                key = s.label or ""
                row = identities.setdefault(
                    key, {"label": key, "segments": 0, "seconds": 0.0}
                )
                row["segments"] += 1
                row["seconds"] = round(row["seconds"] + s.end_sec - s.start_sec, 2)
        payload = {
            "schema_version": "1.0",
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "disclaimer": DISCLAIMER,
            "config_path": Path(config_path).as_posix(),
            "config": config.model_dump(mode="json"),
            "inputs": {
                "source_video": info,
                "features_sha256": sha256_file(features_file),
                "enrolment_sha256": sha256_file(enrolment_path),
                "player_list_path": Path(player_list_path).as_posix(),
                "player_list_sha256": sha256_file(Path(player_list_path)),
            },
            "listed_numbers": {t: sorted(n) for t, n in listed.items()},
            "new_numbers": {t: sorted(n) for t, n in added.items()},
            "new_number_candidates": {t: sorted(n) for t, n in candidates.items()},
            "clear_readings": clear_reads,
            "tracks": len(tracker.results()),
            "identity_events": [
                {**e, "identity": list(e["identity"])} for e in tracker.events
            ],
            "segments": [
                {
                    "track_id": s.track_id,
                    "start_sec": s.start_sec,
                    "end_sec": s.end_sec,
                    "team_id": s.team_id,
                    "number": s.number,
                    "label": s.label,
                    "support": s.support,
                    "readings": s.readings,
                    "status": s.status,
                }
                for s in segments
            ],
            "segment_status": dict(Counter(s.status for s in segments)),
            "point_status": dict(point_status),
            "cut_label": "tracks with a detected switch",
            "fragments_cut": switched,
            "identities": sorted(identities.values(), key=lambda r: r["label"]),
            "crop_check": crop_result,
            "shooter_check": shooter_result,
            "wall_sec": round(time.perf_counter() - started, 2),
        }
        (staging / "tracked_points.json").write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "source_video": info,
                    "point_fields": [
                        "decode_index", "source_time_sec", "box_xyxy",
                        "class_name", "detection_confidence", "team_id",
                        "number", "status",
                    ],
                    "tracks": tracked,
                }
            )
            + "\n",
            encoding="utf-8",
        )  # fmt: skip
        (staging / "identities.json").write_text(
            json.dumps(payload, indent=1) + "\n", encoding="utf-8"
        )
        (staging / "report.md").write_text(
            render_identity_report(
                payload, "Player identities, number in the tracking loop (D040)"
            ),
            encoding="utf-8",
        )
        os.replace(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination / "identities.json"


def _track(
    frames: list[dict[str, Any]],
    histograms: np.ndarray,
    embeddings: np.ndarray | None,
    config: Any,
    tracking: Any,
    allowed: dict[str, set[str]],
    team_of_jersey: dict[str, str],
    centroids: np.ndarray,
    team_of_cluster: dict[int, str],
) -> IdentityTracker:
    tracker = IdentityTracker(tracking.appearance, config)
    for frame in frames:
        ox, oy = frame["camera_offset_px"]
        shift = np.array([ox, oy, ox, oy], dtype=float)
        detections = frame["detections"]
        appearances = [
            None if d["appearance_row"] is None else histograms[d["appearance_row"]]
            for d in detections
        ]
        identities = [
            clear_identity(
                _read(d["number"]), config.clear_reading, team_of_jersey, allowed
            )
            for d in detections
        ]
        tracker.clear_reads += sum(i is not None for i in identities)
        for d, identity in zip(detections, identities, strict=True):
            if identity is not None:
                tracker.readings.setdefault(frame["decode_index"], []).append(
                    (
                        d["bbox_xyxy"],
                        f"{identity[0].replace('team_', '')} {identity[1]}",
                    )
                )
        teams = [
            None
            if d["class_name"] == "referee"
            else colour_team(
                a, centroids, team_of_cluster, config.colour_team.max_distance_ratio
            )
            for d, a in zip(detections, appearances, strict=True)
        ]
        if embeddings is not None:
            bins = histograms.shape[1]
            appearances = [
                join_appearance(a, embeddings[d["embedding_row"]], bins)
                for d, a in zip(detections, appearances, strict=True)
            ]
        tracker.update_with_identities(
            [np.array(d["bbox_xyxy"], dtype=float) - shift for d in detections],
            [d["detection_confidence"] for d in detections],
            appearances,
            identities,
            teams,
        )
    return tracker
