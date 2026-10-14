"""Fragment features and the player-list proposal (TASK 027, D038).

``players enrol`` reads a whole-video probe (``all_frames``) and the
whole-video fragments (``players track --whole-video``), decodes every
tracked frame once and computes, per fragment, the mean torso colour
histogram and the readings of the number boxes inside its boxes (EasyOCR,
D039 operating point). It then clusters the fragments of the enrolment span
into teams and proposes the player list. Writes ``fragments.json`` (the
features, reused by the identity step), ``enrolment.json``, ``report.md``,
``clusters.jpg`` and ``numbers.jpg`` (evidence for the user's check).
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
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from basketvision.errors import BasketVisionError
from basketvision.players.appearance import torso_histogram
from basketvision.players.identity import (
    Fragment,
    FragmentReading,
    hellinger,
    in_span,
    kmeans,
    load_player_identity_config,
    nearest_cluster,
    propose_player_list,
)
from basketvision.players.numbers import (
    NumberReader,
    crop_box,
    jersey_of,
    load_number_reading_config,
)
from basketvision.players.probe import ALL_FRAMES, intersection_over_smaller
from basketvision.utils.files import sha256_file
from basketvision.video.decode import iter_frames
from basketvision.video.metadata import inspect_video
from basketvision.video.sampling import read_frame_timeline

DISCLAIMER = (
    "Label-free proposal: clusters and numbers are what the methods found in "
    "the enrolment span; the user confirms which cluster is which team and "
    "which numbers form the player list."
)


class PlayerIdentityError(BasketVisionError):
    """Raised when fragment features or identities cannot be computed."""


def _torso_stats(frame: np.ndarray, box: list[int]) -> tuple[float, float] | None:
    """Median HSV value and saturation of the torso (for describing clusters)."""
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    torso = frame[
        max(0, int(y1 + 0.15 * height)) : int(y1 + 0.55 * height),
        max(0, int(x1 + 0.2 * width)) : int(x1 + 0.8 * width),
    ]
    if torso.size == 0:
        return None
    hsv = cv2.cvtColor(np.ascontiguousarray(torso), cv2.COLOR_RGB2HSV)
    return float(np.median(hsv[..., 2])), float(np.median(hsv[..., 1]))


def run_player_enrolment(
    config_path: str | Path,
    probe_path: str | Path,
    tracks_path: str | Path,
    source_path: str | Path,
    out: str | Path,
    *,
    progress: Callable[[str], None] | None = None,
) -> Path:
    started = time.perf_counter()
    destination = Path(out)
    if destination.exists():
        raise PlayerIdentityError(f"Refusing to overwrite '{destination}'.")
    say = progress or (lambda _: None)
    config = load_player_identity_config(config_path)
    reading_config = load_number_reading_config(config.number_reading_config)
    source = Path(source_path)
    report = inspect_video(source)
    info = report["source_video"]
    probe_file, tracks_file = Path(probe_path), Path(tracks_path)
    probe = json.loads(probe_file.read_text(encoding="utf-8"))
    tracks_payload = json.loads(tracks_file.read_text(encoding="utf-8"))
    for name, payload in (("probe", probe), ("tracks", tracks_payload)):
        if payload["inputs"]["source_video"]["id"] != info["id"]:
            raise PlayerIdentityError(f"The {name} belongs to a different video.")
    if not any(ALL_FRAMES in r["sets"] for r in probe["frame_records"]):
        raise PlayerIdentityError("The probe was not run with all_frames.")
    records = {r["decode_index"]: r for r in probe["frame_records"]}
    tracks = tracks_payload["tracks"]
    points_of: dict[int, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for track in tracks:
        for point in track["points"]:
            points_of[point["decode_index"]].append((track["track_id"], point))

    reader = NumberReader(reading_config.recognizer)
    width = int(report["probe"]["video_stream"]["width_px"])
    height = int(report["probe"]["video_stream"]["height_px"])
    _, _, timeline = read_frame_timeline(source, ffprobe_executable="ffprobe")
    wanted = [p for p in timeline if p.decode_index in points_of]
    sums: dict[int, np.ndarray] = {}
    counts: dict[int, int] = defaultdict(int)
    torso_stats: dict[int, list[tuple[float, float]]] = defaultdict(list)
    readings: dict[int, list[FragmentReading]] = defaultdict(list)
    rc = config.readings
    for done, (point, frame) in enumerate(
        iter_frames(source, wanted, width_px=width, height_px=height), start=1
    ):
        numbers = [
            d
            for d in records[point.decode_index]["detections"]
            if d["class_name"] == "number"
            and d["detection_confidence"] >= rc.min_detection_confidence
        ]
        for track_id, track_point in points_of[point.decode_index]:
            box = track_point["box"]
            histogram = torso_histogram(frame, box, config.torso, config.bins)
            if histogram is not None:
                sums[track_id] = sums.get(track_id, 0) + histogram
                counts[track_id] += 1
            stats = _torso_stats(frame, box)
            if stats is not None:
                torso_stats[track_id].append(stats)
            inside = [
                d
                for d in numbers
                if intersection_over_smaller(d["bbox_xyxy"], box) >= rc.min_player_ios
            ]
            if not inside:
                continue
            top = max(inside, key=lambda d: d["detection_confidence"])
            crop = crop_box(frame, top["bbox_xyxy"], reading_config.margin)
            if crop is None:
                continue
            reading = reader.read(crop, rc.variant)
            readings[track_id].append(
                FragmentReading(
                    decode_index=point.decode_index,
                    source_time_sec=point.source_time_sec,
                    box=tuple(top["bbox_xyxy"]),
                    detection_confidence=top["detection_confidence"],
                    text=reading.text,
                    ocr_confidence=reading.confidence,
                    jersey=jersey_of(frame, top["bbox_xyxy"], reading_config.jersey),
                )
            )
        if done % 500 == 0:
            say(f"{done}/{len(wanted)} frames")

    fragments = [
        Fragment(
            track_id=t["track_id"],
            start_sec=t["start_sec"],
            end_sec=t["end_sec"],
            points=t["observations"],
            majority_class=t["majority_class"],
            histogram=None
            if t["track_id"] not in sums
            else sums[t["track_id"]] / counts[t["track_id"]],
            readings=sorted(readings[t["track_id"]], key=lambda r: r.source_time_sec),
        )
        for t in tracks
    ]
    teams = config.teams
    enrolment = config.enrolment
    pool = [
        f
        for f in fragments
        if f.histogram is not None
        and f.majority_class != "referee"
        and f.points >= teams.min_fragment_points
        and in_span(f, enrolment.start_sec, enrolment.end_sec)
    ]
    if len(pool) < teams.clusters:
        raise PlayerIdentityError("Too few fragments in the enrolment span.")
    centroids, _ = kmeans(
        np.array([hellinger(f.histogram) for f in pool]),
        teams.clusters,
        seed=teams.seed,
        iterations=teams.iterations,
    )
    # Referee fragments (detector class majority) get no team cluster.
    cluster_of = {
        f.track_id: None
        if f.histogram is None or f.majority_class == "referee"
        else nearest_cluster(
            hellinger(f.histogram), centroids, teams.max_distance_ratio
        )
        for f in fragments
    }
    proposal = propose_player_list(fragments, config)
    clusters = []
    for index in range(teams.clusters):
        members = [f for f in fragments if cluster_of[f.track_id] == index]
        in_pool = [f for f in pool if cluster_of[f.track_id] == index]
        stats = [s for f in members for s in torso_stats[f.track_id]]
        jerseys = [r.jersey for f in members for r in f.readings]
        clusters.append(
            {
                "cluster": index,
                "fragments": len(members),
                "fragments_in_enrolment": len(in_pool),
                "points": sum(f.points for f in members),
                "referee_majority_fragments": sum(
                    f.majority_class == "referee" for f in members
                ),
                "torso_median_value": float(np.median([s[0] for s in stats]))
                if stats
                else None,
                "torso_median_saturation": float(np.median([s[1] for s in stats]))
                if stats
                else None,
                "number_box_jerseys": dict(sorted(Counter(jerseys).items())),
            }
        )
    say("features and clusters done")

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    try:
        _evidence_sheets(
            staging, source, timeline, width, height, fragments, pool, cluster_of,
            clusters, proposal, (enrolment.start_sec, enrolment.end_sec),
        )  # fmt: skip
        fragments_payload = {
            "schema_version": "1.0",
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "config_path": Path(config_path).as_posix(),
            "config": config.model_dump(mode="json"),
            "number_reading_config": reading_config.model_dump(mode="json"),
            "inputs": {
                "source_video": info,
                "probe_path": probe_file.as_posix(),
                "probe_sha256": sha256_file(probe_file),
                "tracks_path": tracks_file.as_posix(),
                "tracks_sha256": sha256_file(tracks_file),
            },
            "fragments": [_fragment_json(f) for f in fragments],
        }
        (staging / "fragments.json").write_text(
            json.dumps(fragments_payload) + "\n", encoding="utf-8"
        )
        enrolment_payload = {
            "schema_version": "1.0",
            "created_at_utc": fragments_payload["created_at_utc"],
            "disclaimer": DISCLAIMER,
            "config": config.model_dump(mode="json"),
            "fragments_sha256": sha256_file(staging / "fragments.json"),
            "enrolment_span_sec": [enrolment.start_sec, enrolment.end_sec],
            "fragments": len(fragments),
            "fragments_in_pool": len(pool),
            "fragments_without_team": sum(v is None for v in cluster_of.values()),
            "readings": sum(len(f.readings) for f in fragments),
            "centroids": centroids.round(6).tolist(),
            "cluster_of": {str(k): v for k, v in cluster_of.items()},
            "clusters": clusters,
            "referee_fragments": sum(f.majority_class == "referee" for f in fragments),
            "numbers_by_jersey": proposal,
            "wall_sec": round(time.perf_counter() - started, 2),
        }
        (staging / "enrolment.json").write_text(
            json.dumps(enrolment_payload, indent=1) + "\n", encoding="utf-8"
        )
        (staging / "report.md").write_text(
            _render_report(enrolment_payload), encoding="utf-8"
        )
        os.replace(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination / "enrolment.json"


def _fragment_json(fragment: Fragment) -> dict[str, Any]:
    return {
        "track_id": fragment.track_id,
        "start_sec": fragment.start_sec,
        "end_sec": fragment.end_sec,
        "points": fragment.points,
        "majority_class": fragment.majority_class,
        "histogram": None
        if fragment.histogram is None
        else [round(float(v), 6) for v in fragment.histogram],
        "readings": [
            {
                "decode_index": r.decode_index,
                "source_time_sec": r.source_time_sec,
                "box": list(r.box),
                "detection_confidence": round(r.detection_confidence, 4),
                "text": r.text,
                "ocr_confidence": round(r.ocr_confidence, 4),
                "jersey": r.jersey,
            }
            for r in fragment.readings
        ],
    }


def load_fragments(path: str | Path) -> tuple[dict[str, Any], list[Fragment]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    fragments = [
        Fragment(
            track_id=f["track_id"],
            start_sec=f["start_sec"],
            end_sec=f["end_sec"],
            points=f["points"],
            majority_class=f["majority_class"],
            histogram=None
            if f["histogram"] is None
            else np.array(f["histogram"], dtype=np.float32),
            readings=[
                FragmentReading(
                    decode_index=r["decode_index"],
                    source_time_sec=r["source_time_sec"],
                    box=tuple(r["box"]),
                    detection_confidence=r["detection_confidence"],
                    text=r["text"],
                    ocr_confidence=r["ocr_confidence"],
                    jersey=r["jersey"],
                )
                for r in f["readings"]
            ],
        )
        for f in payload["fragments"]
    ]
    return payload, fragments


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except OSError:
        return ImageFont.load_default()


def _evidence_sheets(
    staging: Path,
    source: Path,
    timeline: list[Any],
    width: int,
    height: int,
    fragments: list[Fragment],
    pool: list[Fragment],
    cluster_of: dict[int, int | None],
    clusters: list[dict[str, Any]],
    proposal: dict[str, list[dict[str, Any]]],
    enrolment_span: tuple[float, float],
) -> None:
    """``clusters.jpg``: 12 torso crops per cluster (enrolment fragments);
    ``numbers.jpg``: up to 6 most confident number crops per listed number."""
    person_jobs: list[tuple[int, int, tuple[int, ...], str]] = []  # row, idx, box
    for cluster in clusters:
        members = sorted(
            (f for f in pool if cluster_of[f.track_id] == cluster["cluster"]),
            key=lambda f: -f.points,
        )[:12]
        for f in members:
            reading_frames = f.readings or []
            # The middle reading frame, else the fragment's start frame is not
            # known here: use the first reading or skip.
            if reading_frames:
                r = reading_frames[len(reading_frames) // 2]
                person_jobs.append(
                    (cluster["cluster"], r.decode_index, r.box, f"#{f.track_id}")
                )
    number_jobs: list[tuple[str, int, tuple[int, ...], str]] = []
    for jersey, rows in proposal.items():
        for row in rows:
            if not row["proposed"]:
                continue
            candidates = [
                r
                for f in fragments
                if f.majority_class != "referee"
                for r in f.readings
                if r.text == row["number"]
                and r.jersey == jersey
                and enrolment_span[0] <= r.source_time_sec < enrolment_span[1]
            ]
            candidates.sort(key=lambda r: -r.ocr_confidence)
            for r in candidates[:6]:
                number_jobs.append(
                    (
                        f"{jersey} · {row['number']}",
                        r.decode_index,
                        r.box,
                        f"{r.source_time_sec:.1f}s",
                    )
                )
    wanted = {j[1] for j in person_jobs} | {j[1] for j in number_jobs}
    tiles: dict[tuple[int, tuple[int, ...]], Image.Image] = {}
    for point, frame in iter_frames(
        source,
        [p for p in timeline if p.decode_index in wanted],
        width_px=width,
        height_px=height,
    ):
        for _, index, box, _ in [*person_jobs, *number_jobs]:
            if index == point.decode_index:
                crop = crop_box(frame, box, 0.6)
                if crop is not None:
                    tiles[(index, box)] = Image.fromarray(crop)
    _sheet(staging / "clusters.jpg", person_jobs, tiles, lambda j: f"cluster {j[0]}")
    _sheet(staging / "numbers.jpg", number_jobs, tiles, lambda j: j[0])


def _sheet(
    path: Path,
    jobs: list[tuple[Any, int, tuple[int, ...], str]],
    tiles: dict[tuple[int, tuple[int, ...]], Image.Image],
    row_of: Callable[[tuple[Any, ...]], str],
) -> None:
    rows: dict[str, list[tuple[Any, ...]]] = defaultdict(list)
    for job in jobs:
        rows[row_of(job)].append(job)
    cell, label_w, font = 130, 200, _font(16)
    columns = max((len(v) for v in rows.values()), default=1)
    sheet = Image.new(
        "RGB", (label_w + columns * cell, max(1, len(rows)) * (cell + 22)), "white"
    )
    draw = ImageDraw.Draw(sheet)
    for r, (name, row_jobs) in enumerate(rows.items()):
        y = r * (cell + 22)
        draw.text((6, y + cell // 2), name, fill=(0, 0, 0), font=font)
        for c, job in enumerate(row_jobs):
            tile = tiles.get((job[1], job[2]))
            if tile is None:
                continue
            tile = tile.copy()
            tile.thumbnail((cell - 6, cell - 6))
            sheet.paste(tile, (label_w + c * cell, y))
            draw.text(
                (label_w + c * cell, y + cell), job[3], fill=(90, 90, 90), font=font
            )
    sheet.save(path, quality=90)


def _render_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Player list proposal (TASK 027)",
        "",
        payload["disclaimer"],
        "",
        f"- Enrolment span: {payload['enrolment_span_sec'][0]:g}–"
        f"{payload['enrolment_span_sec'][1]:g} s; fragments {payload['fragments']} "
        f"({payload['fragments_in_pool']} clustered), without a team "
        f"{payload['fragments_without_team']}; number readings "
        f"{payload['readings']}; wall {payload['wall_sec']:.0f} s",
        "",
        f"- Referee fragments (detector class majority, not clustered): "
        f"{payload['referee_fragments']}",
        "",
        "| Cluster | Fragments (enrolment) | Points | Torso median V / S "
        "| Number boxes by jersey |",
        "|---|---|---|---|---|",
    ]
    for c in payload["clusters"]:
        value = c["torso_median_value"]
        saturation = c["torso_median_saturation"]
        lines.append(
            f"| {c['cluster']} | {c['fragments']} ({c['fragments_in_enrolment']}) "
            f"| {c['points']} | "
            + ("–" if value is None else f"{value:.0f} / {saturation:.0f}")
            + " | "
            + ", ".join(f"{k} {v}" for k, v in c["number_box_jerseys"].items())
            + " |"
        )
    for jersey, rows in payload["numbers_by_jersey"].items():
        lines += [
            "",
            f"## Numbers on the {jersey} jersey in the enrolment span",
            "",
            "| Number | Fragments voting it | Readings | Proposed |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {n['number']} | {n['fragments']} | {n['readings']} | "
            f"{'yes' if n['proposed'] else 'no'} |"
            for n in rows
        ] or ["| – | | | |"]
    lines.append("")
    return "\n".join(lines)
