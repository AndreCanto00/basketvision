"""Assign identities to the whole-video fragments (TASK 027, D038).

``players identify`` reads the outputs of ``players enrol`` (fragments and
team clusters), the whole-video tracks and the user-confirmed player list.
Each fragment gets a team (number-box jersey, else colour cluster; referees
by class) and is cut and resolved into segments with a jersey number from
the closed set of its team (plus new numbers read consistently); two
overlapping segments with one identity keep only the better supported.
With ``--crop-labels`` (reviewed identity crops of the test span) the
identities are measured; with ``--ground-truth`` the annotated shooters are
looked up around the release. Writes ``identities.json``, ``report.md`` and
optionally ``identities.mp4`` (every frame with identity labels).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from basketvision.annotation.identity_labels import load_identity_crops, split_label
from basketvision.annotation.player_list import load_player_list
from basketvision.annotation.schema import GroundTruthManifest, SourceVideo
from basketvision.errors import BasketVisionError
from basketvision.players.appearance_tracker import iou
from basketvision.players.identity import (
    Segment,
    fragment_team,
    load_player_identity_config,
    new_numbers,
    resolve_conflicts,
    segment_fragment,
)
from basketvision.players.identity_run import load_fragments
from basketvision.utils.files import sha256_file
from basketvision.video.decode import iter_frames
from basketvision.video.metadata import inspect_video
from basketvision.video.overlay import OverlayWriter, even_size
from basketvision.video.sampling import read_frame_timeline

DISCLAIMER = (
    "Identities are team + jersey number from a user-confirmed player list. "
    "The crop measurement covers crops whose number is visible in the crop; "
    "identities carried along a fragment where the number is hidden cannot be "
    "checked against those labels. Small samples are anecdotes."
)
TEAM_COLOURS = {"team_a": (230, 60, 60), "team_b": (60, 120, 255)}


class PlayerIdentityAssignError(BasketVisionError):
    """Raised when identities cannot be assigned."""


def run_player_identity(
    config_path: str | Path,
    enrolment_dir: str | Path,
    tracks_path: str | Path,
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
        raise PlayerIdentityAssignError(f"Refusing to overwrite '{destination}'.")
    say = progress or (lambda _: None)
    config = load_player_identity_config(config_path)
    source = Path(source_path)
    report = inspect_video(source)
    info = report["source_video"]
    source_video = SourceVideo(
        id=info["id"], path=info["path"], duration_sec=info["duration_sec"]
    )
    enrolment_path = Path(enrolment_dir) / "enrolment.json"
    fragments_path = Path(enrolment_dir) / "fragments.json"
    enrolment = json.loads(enrolment_path.read_text(encoding="utf-8"))
    players = load_player_list(player_list_path, source_video)
    if players.enrolment_sha256 != sha256_file(enrolment_path):
        raise PlayerIdentityAssignError(
            "The player list confirms a different enrolment.json."
        )
    if enrolment["fragments_sha256"] != sha256_file(fragments_path):
        raise PlayerIdentityAssignError("fragments.json does not match enrolment.")
    _, fragments = load_fragments(fragments_path)
    tracks_file = Path(tracks_path)
    tracks = json.loads(tracks_file.read_text(encoding="utf-8"))["tracks"]
    cluster_of = {int(k): v for k, v in enrolment["cluster_of"].items()}

    identity = config.identity
    team_of_jersey = {t.jersey: t.team_id for t in players.teams}
    jersey_of_team = {t.team_id: t.jersey for t in players.teams}
    listed = {t.team_id: set(t.numbers) for t in players.teams}
    added = new_numbers(fragments, listed, team_of_jersey, config, identity)
    allowed = {t: listed[t] | added.get(t, set()) for t in listed}

    segments: list[Segment] = []
    for fragment in fragments:
        team_id = fragment_team(
            fragment,
            players.team_of_cluster(cluster_of.get(fragment.track_id)),
            team_of_jersey,
            config,
            identity,
        )
        segments += segment_fragment(
            fragment,
            team_id,
            allowed.get(team_id, set()),
            jersey_of_team.get(team_id),
            config,
        )
    points_of = {t["track_id"]: t["points"] for t in tracks}

    def box_at(track_id: int, time_sec: float) -> list[int] | None:
        points = points_of.get(track_id) or []
        if not points:
            return None
        return min(points, key=lambda p: abs(p["source_time_sec"] - time_sec))["box"]

    def same_place(a: Segment, b: Segment) -> bool:
        middle = (max(a.start_sec, b.start_sec) + min(a.end_sec, b.end_sec)) / 2
        box_a, box_b = box_at(a.track_id, middle), box_at(b.track_id, middle)
        return (
            box_a is not None
            and box_b is not None
            and iou(box_a, box_b) >= identity.same_place_min_iou
        )

    resolve_conflicts(segments, identity, same_place)
    by_track: dict[int, list[Segment]] = defaultdict(list)
    for segment in segments:
        by_track[segment.track_id].append(segment)
    for parts in by_track.values():
        parts.sort(key=lambda s: s.start_sec)

    def label_at(track_id: int, time_sec: float) -> Segment | None:
        parts = by_track.get(track_id, [])
        index = bisect_right([s.start_sec for s in parts], time_sec) - 1
        return parts[max(0, index)] if parts else None

    point_status: Counter[str] = Counter()
    labelled_points: dict[int, list[tuple[list[int], Segment]]] = defaultdict(list)
    for track in tracks:
        for point in track["points"]:
            segment = label_at(track["track_id"], point["source_time_sec"])
            if segment is None:
                continue
            point_status[segment.status] += 1
            labelled_points[point["decode_index"]].append((point["box"], segment))
    say(f"{len(segments)} segments")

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

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    try:
        if video:
            write_identity_overlay(
                staging / "identities.mp4",
                source,
                report,
                labelled_points,
                overlay_width_px,
            )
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
                "enrolment_path": enrolment_path.as_posix(),
                "enrolment_sha256": sha256_file(enrolment_path),
                "fragments_sha256": sha256_file(fragments_path),
                "tracks_path": tracks_file.as_posix(),
                "tracks_sha256": sha256_file(tracks_file),
                "player_list_path": Path(player_list_path).as_posix(),
                "player_list_sha256": sha256_file(Path(player_list_path)),
            },
            "listed_numbers": {t: sorted(n) for t, n in listed.items()},
            "new_numbers": {t: sorted(n) for t, n in added.items()},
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
            "fragments_cut": sum(1 for parts in by_track.values() if len(parts) > 1),
            "identities": sorted(identities.values(), key=lambda r: r["label"]),
            "crop_check": crop_result,
            "shooter_check": shooter_result,
            "wall_sec": round(time.perf_counter() - started, 2),
        }
        (staging / "identities.json").write_text(
            json.dumps(payload, indent=1) + "\n", encoding="utf-8"
        )
        (staging / "report.md").write_text(
            render_identity_report(payload), encoding="utf-8"
        )
        os.replace(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination / "identities.json"


def crop_check(
    labels_file: Path,
    source_video: SourceVideo,
    labelled_points: dict[int, list[tuple[list[int], Segment]]],
    allowed: dict[str, set[str]],
    min_iou: float = 0.5,
) -> dict[str, Any]:
    """Compare the identity of the fragment point under each reviewed crop."""
    manifest = load_identity_crops(labels_file, source_video)
    rows = []
    for crop in manifest.crops:
        if not crop.reviewed or crop.label is None:
            continue
        best, best_iou = None, min_iou
        for box, segment in labelled_points.get(crop.decode_index, []):
            overlap = iou(box, crop.box_xyxy)
            if overlap >= best_iou:
                best, best_iou = segment, overlap
        rows.append(
            {
                "crop_id": crop.crop_id,
                "label": crop.label,
                "predicted": None if best is None else best.label,
                "status": None if best is None else best.status,
            }
        )

    def team(label: str | None) -> str | None:
        if label is None:
            return None
        return "referee" if label == "referee" else split_label(label)[0]

    team_rows = [r for r in rows if team(r["label"]) is not None]
    team_counts = Counter(
        "no_track"
        if r["status"] is None
        else "abstained"
        if team(r["predicted"]) is None
        else "correct"
        if team(r["predicted"]) == team(r["label"])
        else "wrong"
        for r in team_rows
    )
    numbered = [r for r in rows if split_label(r["label"])[1] is not None]
    number_counts: Counter[str] = Counter()
    errors = []
    for r in numbered:
        predicted = r["predicted"]
        if r["status"] is None:
            number_counts["no_track"] += 1
        elif predicted is None or split_label(predicted)[1] is None:
            if team(predicted) not in (None, team(r["label"])):
                number_counts["wrong_team"] += 1
                errors.append(r)
            else:
                number_counts["abstained"] += 1
        elif predicted == r["label"]:
            number_counts["correct"] += 1
        else:
            number_counts["wrong"] += 1
            errors.append(r)
    hidden = [
        r
        for r in rows
        if "#" in r["label"]
        and split_label(r["label"])[1] is None
        and r["predicted"] is not None
        and split_label(r["predicted"])[1] is not None
    ]
    not_players = [
        r
        for r in rows
        if r["label"] in ("other", "not_evaluable")
        and r["predicted"] not in (None, "referee")
    ]
    labelled_numbers = {
        split_label(r["label"])
        for r in numbered
        if split_label(r["label"])[1] not in allowed.get(team(r["label"]) or "", set())
    }
    return {
        "path": labels_file.as_posix(),
        "sha256": sha256_file(labels_file),
        "complete": manifest.is_complete,
        "reviewed_crops": len(rows),
        "matched_to_a_fragment": sum(r["status"] is not None for r in rows),
        "team": {"crops": len(team_rows), **team_counts},
        "number": {"crops": len(numbered), **number_counts},
        "number_errors": errors,
        "hidden_number_crops_given_a_number": len(hidden),
        "hidden_number_crops_given_a_number_by_label": dict(
            Counter(f"{r['label']} -> {r['predicted']}" for r in hidden)
        ),
        "other_or_not_evaluable_given_a_player": len(not_players),
        "labelled_numbers_outside_the_list": sorted(
            f"{t}#{n}" for t, n in labelled_numbers
        ),
        "rows": rows,
    }


def shooter_check(
    truth_path: Path,
    source_video: SourceVideo,
    segments: list[Segment],
    span: tuple[float, float],
    before_sec: float = 1.0,
    after_sec: float = 0.5,
) -> dict[str, Any]:
    """Is the annotated shooter's identity present around the release?"""
    truth = GroundTruthManifest.model_validate_json(truth_path.read_text("utf-8"))
    if truth.source_video.id != source_video.id:
        raise PlayerIdentityAssignError("Ground truth of a different video.")
    shots = []
    for item in sorted(truth.annotations, key=lambda a: a.anchor_sec):
        if item.shooter_team_id is None:
            continue
        release = item.shot_release_sec or item.anchor_sec
        label = f"{item.shooter_team_id}#{item.shooter_jersey_number or '?'}"
        start, end = release - before_sec, release + after_sec
        present = sorted(
            {
                s.label
                for s in segments
                if s.number is not None and s.start_sec < end and s.end_sec > start
            }
            - {None}
        )
        shots.append(
            {
                "event_id": item.event_id,
                "release_sec": release,
                "in_enrolment_span": release < span[1],
                "shooter": label,
                "identities_present": present,
                "shooter_present": label in present,
            }
        )
    return {
        "window": f"release - {before_sec} s to release + {after_sec} s",
        "shots": shots,
    }


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except OSError:
        return ImageFont.load_default()


def write_identity_overlay(
    path: Path,
    source: Path,
    report: dict[str, Any],
    labelled_points: dict[int, list[tuple[list[int], Segment]]],
    width_px: int,
    readings: dict[int, list[tuple[list[int], str]]] | None = None,
) -> None:
    """Every frame with identity labels; ``~`` marks an identity carried
    between checks. With ``readings``, boxes whose number is clearly read in
    that frame get a thick yellow border and the reading below the box."""
    width = int(report["probe"]["video_stream"]["width_px"])
    height = int(report["probe"]["video_stream"]["height_px"])
    scale = width_px / width
    out_w, out_h = even_size(width_px), even_size(height * scale)
    _, _, timeline = read_frame_timeline(source, ffprobe_executable="ffprobe")
    font, small = _font(22), _font(16)
    writer = OverlayWriter(path, out_w, out_h, 30.0)
    try:
        for point, frame in iter_frames(
            source, timeline, width_px=width, height_px=height
        ):
            image = Image.fromarray(frame).resize((out_w, out_h))
            draw = ImageDraw.Draw(image)
            for box, segment in labelled_points.get(point.decode_index, []):
                x1, y1, x2, y2 = (v * scale for v in box)
                colour = TEAM_COLOURS.get(segment.team_id or "", (150, 150, 150))
                if segment.team_id == "referee":
                    colour = (40, 40, 40)
                draw.rectangle((x1, y1, x2, y2), outline=colour, width=3)
                label = segment.label or "?"
                tag = (
                    "R"
                    if label == "referee"
                    else label.replace("team_", "").replace("#", " ")
                ) + f" ·{segment.track_id}"
                if segment.status == "carried":
                    tag = "~" + tag
                draw.rectangle((x1, y1 - 20, x1 + 9 * len(tag) + 6, y1), fill=colour)
                draw.text((x1 + 3, y1 - 19), tag, fill=(255, 255, 255), font=small)
            for box, text in (readings or {}).get(point.decode_index, []):
                x1, y1, x2, y2 = (v * scale for v in box)
                draw.rectangle((x1, y1, x2, y2), outline=(255, 230, 0), width=6)
                read = f"read {text}"
                draw.rectangle(
                    (x1, y2, x1 + 9 * len(read) + 6, y2 + 20), fill=(255, 230, 0)
                )
                draw.text((x1 + 3, y2 + 1), read, fill=(0, 0, 0), font=small)
            draw.rectangle((0, 0, out_w, 30), fill=(0, 0, 0))
            legend = "label: team number · track (~ carried)"
            if readings is not None:
                legend += "   yellow: number clearly read in this frame"
            draw.text(
                (8, 3),
                f"t={point.source_time_sec:6.2f}s   {legend}",
                fill=(255, 255, 0),
                font=font,
            )
            writer.write(image)
    finally:
        writer.close()


def render_identity_report(
    payload: dict[str, Any], title: str = "Player identities (TASK 027)"
) -> str:
    points = payload["point_status"]
    total = sum(points.values()) or 1
    lines = [
        f"# {title}",
        "",
        payload["disclaimer"],
        "",
        f"- Listed numbers: {payload['listed_numbers']}; new numbers added: "
        f"{payload['new_numbers']}",
        f"- Segments: {payload['segment_status']}; "
        + payload.get("cut_label", "fragments cut")
        + f": {payload['fragments_cut']}",
        "- Tracked observations by status: "
        + ", ".join(f"{k} {v} ({v / total:.0%})" for k, v in sorted(points.items())),
        "",
        "| Identity | Segments | Seconds |",
        "|---|---|---|",
    ]
    lines += [
        f"| {r['label']} | {r['segments']} | {r['seconds']:.1f} |"
        for r in payload["identities"]
    ]
    check = payload["crop_check"]
    if check is not None:
        team, number = check["team"], check["number"]
        lines += [
            "",
            f"## Check against the identity crops ({check['reviewed_crops']} "
            f"reviewed, complete: {check['complete']}; "
            f"{check['matched_to_a_fragment']} on a fragment)",
            "",
            f"- Team ({team['crops']} crops with a team or referee): "
            + ", ".join(f"{k} {v}" for k, v in team.items() if k != "crops"),
            f"- Number ({number['crops']} crops with a visible number): "
            + ", ".join(f"{k} {v}" for k, v in number.items() if k != "crops"),
            f"- Crops whose number is hidden but given one by the fragment: "
            f"{check['hidden_number_crops_given_a_number']} (not checkable here)",
            f"- Other / not evaluable crops given a player identity: "
            f"{check['other_or_not_evaluable_given_a_player']}",
            f"- Labelled numbers outside the list: "
            f"{', '.join(check['labelled_numbers_outside_the_list']) or 'none'}",
            "",
            "Number errors:",
            "",
        ]
        lines += [
            f"- {e['crop_id']}: label {e['label']}, predicted {e['predicted']}"
            for e in check["number_errors"]
        ] or ["- none"]
    shooters = payload["shooter_check"]
    if shooters is not None:
        lines += [
            "",
            f"## Annotated shooters ({shooters['window']})",
            "",
            "| Event | Release s | Enrolment span | Shooter | Present | Identities "
            "present |",
            "|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {s['event_id']} | {s['release_sec']:.0f} | "
            f"{'yes' if s['in_enrolment_span'] else 'no'} | {s['shooter']} | "
            f"{'yes' if s['shooter_present'] else 'no'} | "
            f"{', '.join(s['identities_present']) or '–'} |"
            for s in shooters["shots"]
        ]
    lines.append("")
    return "\n".join(lines)
