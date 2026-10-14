"""Run shooter attribution on the classified shots (TASK 029).

Reads the shot classifier's ``shots.json`` (``first_above_rim_sec``), the
ball tracks (``ball_tracks.json``, observed ball per frame) and the
per-frame identities of ``players track-identities``
(``tracked_points.json``); writes ``shooters.json``, ``report.md`` and
``shooters.jpg`` (the release frame of each shot around the ball, chosen
player green, alternatives orange). With ``--ground-truth`` the annotated
shooters are compared.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from basketvision.annotation.schema import GroundTruthManifest
from basketvision.errors import BasketVisionError
from basketvision.players.shooter import (
    Candidate,
    Decision,
    Holder,
    decide,
    load_shooter_config,
    track_identity,
)
from basketvision.utils.files import sha256_file
from basketvision.video.decode import iter_frames
from basketvision.video.metadata import inspect_video
from basketvision.video.sampling import read_frame_timeline

DISCLAIMER = (
    "The rule's thresholds were chosen after looking at the 9 annotated "
    "shots: the comparison with the annotated shooters is in-sample and an "
    "anecdote. Null means ambiguous or no ball observed, never a guess."
)
SHOT_DECISIONS = ("made", "missed", "uncertain")


class ShooterAttributionError(BasketVisionError):
    """Raised when shooters cannot be attributed."""


def _holder_json(h: Holder | None) -> dict[str, Any] | None:
    if h is None:
        return None
    return {
        "track_id": h.track_id,
        "holding_frames": h.frames,
        "min_distance_box_heights": round(h.min_distance, 3),
        "last_holding_sec": h.last_sec,
        "last_holding_decode_index": h.last_decode_index,
        "box_xyxy": h.last.box,
        "team_id": h.last.team_id,
        "number": h.last.number,
        "identity_status": h.last.status,
        "shot_classes": h.classes,
    }


def run_shooter_attribution(
    config_path: str | Path,
    shots_path: str | Path,
    ball_tracks_path: str | Path,
    identities_dir: str | Path,
    source_path: str | Path,
    out: str | Path,
    *,
    ground_truth: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> Path:
    started = time.perf_counter()
    destination = Path(out)
    if destination.exists():
        raise ShooterAttributionError(f"Refusing to overwrite '{destination}'.")
    say = progress or (lambda _: None)
    config = load_shooter_config(config_path)
    source = Path(source_path)
    report = inspect_video(source)
    info = report["source_video"]
    shots_file, ball_file = Path(shots_path), Path(ball_tracks_path)
    points_file = Path(identities_dir) / "tracked_points.json"
    shots_payload = json.loads(shots_file.read_text(encoding="utf-8"))
    ball_payload = json.loads(ball_file.read_text(encoding="utf-8"))
    points_payload = json.loads(points_file.read_text(encoding="utf-8"))
    if points_payload["source_video"]["id"] != info["id"]:
        raise ShooterAttributionError("The identities belong to a different video.")
    ball = {
        f["decode_index"]: f
        for f in ball_payload["frames"]
        if f["status"] == "observed" and f.get("box") is not None
    }
    fields = points_payload["point_fields"]
    tracks = {t["track_id"]: t for t in points_payload["tracks"]}
    by_frame: dict[int, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    classes: dict[int, list[tuple[float, str]]] = defaultdict(list)
    for track in points_payload["tracks"]:
        if track["referee"]:
            continue
        for raw in track["points"]:
            point = dict(zip(fields, raw, strict=True))
            by_frame[point["decode_index"]].append((track["track_id"], point))
            classes[track["track_id"]].append(
                (point["source_time_sec"], point["class_name"])
            )
    times = sorted((f["source_time_sec"], i) for i, f in ball.items())

    candidates: dict[int, list[Candidate]] = {
        decode_index: [
            Candidate(
                track_id, p["box_xyxy"], p["team_id"], p["number"], p["status"],
                p["class_name"],
            )
            for track_id, p in points
        ]
        for decode_index, points in by_frame.items()
    }  # fmt: skip
    rows = []
    for shot in shots_payload["shots"]:
        top = shot.get("first_above_rim_sec")
        if shot["decision"] not in SHOT_DECISIONS or top is None:
            continue
        window = [
            (decode_index, when, ball[decode_index]["box"])
            for when, decode_index in times
            if top - config.window_sec <= when <= top
        ]
        rows.append((shot, decide(window, candidates, classes, top, config)))
    say(f"{len(rows)} shots")

    def identity(decision: Decision) -> dict[str, Any]:
        chosen = decision.shooter
        if chosen is None:
            return {"team_id": None, "number": None, "number_source": None}
        team, number, gap = chosen.last.team_id, chosen.last.number, None
        source = "last_holding_point" if number is not None else None
        if number is None:
            span_team, span_number, gap = track_identity(
                tracks[chosen.track_id],
                chosen.last_sec,
                config.max_identity_gap_sec,
            )
            if span_number is not None and span_team in (team, None):
                team, number, source = span_team or team, span_number, "track_span"
        return {
            "team_id": team,
            "number": number,
            "number_source": source,
            "identity_gap_sec": gap,
        }

    results = []
    for shot, decision in rows:
        attributed = identity(decision)
        shown = decision.shooter or (
            decision.alternatives[0] if decision.alternatives else None
        )
        results.append(
            {
                "candidate_id": shot["candidate_id"],
                "decision": shot["decision"],
                "hoop_side": shot["hoop_side"],
                "first_above_rim_sec": shot["first_above_rim_sec"],
                "ascent_start_sec": decision.ascent_start_sec,
                "apex_sec": decision.apex_sec,
                "reason": decision.reason,
                "ball_frames_in_window": decision.frames_with_ball,
                "shooter": _holder_json(decision.shooter),
                "shooter_team_id": attributed["team_id"],
                "shooter_number": attributed["number"],
                "number_source": attributed["number_source"],
                "identity_gap_sec": attributed.get("identity_gap_sec"),
                "alternatives": [_holder_json(h) for h in decision.alternatives],
                "sheet_decode_index": None
                if shown is None
                else shown.last_decode_index,
                "sheet_sec": None if shown is None else shown.last_sec,
            }
        )

    evaluation = None
    if ground_truth is not None:
        evaluation = _evaluate(Path(ground_truth), info["id"], shots_payload, results)

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    try:
        _write_sheet(staging / "shooters.jpg", source, report, results, ball)
        payload = {
            "schema_version": "1.0",
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "disclaimer": DISCLAIMER,
            "config_path": Path(config_path).as_posix(),
            "config": config.model_dump(mode="json"),
            "inputs": {
                "source_video": info,
                "shots_path": shots_file.as_posix(),
                "shots_sha256": sha256_file(shots_file),
                "ball_tracks_path": ball_file.as_posix(),
                "ball_tracks_sha256": sha256_file(ball_file),
                "tracked_points_path": points_file.as_posix(),
                "tracked_points_sha256": sha256_file(points_file),
            },
            "shots": results,
            "evaluation": evaluation,
            "wall_sec": round(time.perf_counter() - started, 2),
        }
        (staging / "shooters.json").write_text(
            json.dumps(payload, indent=1) + "\n", encoding="utf-8"
        )
        (staging / "report.md").write_text(_render(payload), encoding="utf-8")
        os.replace(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination / "shooters.json"


def _evaluate(
    truth_path: Path,
    video_id: str,
    shots_payload: dict[str, Any],
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    truth = GroundTruthManifest.model_validate_json(truth_path.read_text("utf-8"))
    if truth.source_video.id != video_id:
        raise ShooterAttributionError("Ground truth of a different video.")
    candidate_of = {
        e["event_id"]: e["candidates"]
        for e in shots_payload.get("ground_truth_match", {}).get("events", [])
    }
    by_candidate = {r["candidate_id"]: r for r in results}
    rows = []
    for item in sorted(truth.annotations, key=lambda a: a.anchor_sec):
        if item.shooter_team_id is None:
            continue
        result = next(
            (by_candidate[c] for c in candidate_of.get(item.event_id, [])
             if c in by_candidate),
            None,
        )  # fmt: skip
        team = None if result is None else result["shooter_team_id"]
        number = None if result is None else result["shooter_number"]
        rows.append(
            {
                "event_id": item.event_id,
                "candidate_id": None if result is None else result["candidate_id"],
                "truth_team_id": item.shooter_team_id,
                "truth_number": item.shooter_jersey_number,
                "team_id": team,
                "number": number,
                "team": "null"
                if team is None
                else "correct"
                if team == item.shooter_team_id
                else "wrong",
                "number_outcome": "null"
                if number is None
                else "correct"
                if number == item.shooter_jersey_number and team == item.shooter_team_id
                else "wrong",
            }
        )

    def count(key: str) -> dict[str, int]:
        out = {"correct": 0, "wrong": 0, "null": 0}
        for row in rows:
            out[row[key]] += 1
        return out

    return {
        "ground_truth_path": truth_path.as_posix(),
        "ground_truth_sha256": sha256_file(truth_path),
        "shots": rows,
        "team": count("team"),
        "number": count("number_outcome"),
    }


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except OSError:
        return ImageFont.load_default()


def _write_sheet(
    path: Path,
    source: Path,
    report: dict[str, Any],
    results: list[dict[str, Any]],
    ball: dict[int, dict[str, Any]],
    tile: tuple[int, int] = (480, 360),
    half: tuple[int, int] = (300, 225),
) -> None:
    """Release frame of each shot around the ball; boxes and distances."""
    width = int(report["probe"]["video_stream"]["width_px"])
    height = int(report["probe"]["video_stream"]["height_px"])
    wanted = {r["sheet_decode_index"] for r in results} - {None}
    _, _, timeline = read_frame_timeline(source, ffprobe_executable="ffprobe")
    points = [p for p in timeline if p.decode_index in wanted]
    frames = {
        point.decode_index: frame
        for point, frame in iter_frames(
            source, points, width_px=width, height_px=height
        )
    }
    columns = 3
    rows = max(1, -(-len(results) // columns))
    sheet = Image.new("RGB", (tile[0] * columns, (tile[1] + 40) * rows), (20, 20, 20))
    font = _font(15)
    for index, result in enumerate(results):
        x0, y0 = (index % columns) * tile[0], (index // columns) * (tile[1] + 40)
        decode_index = result["sheet_decode_index"]
        caption = (
            f"{result['candidate_id']} {result['decision']} "
            f"t={result['sheet_sec'] or result['first_above_rim_sec']:.2f}s "
            f"{result['reason']} -> {result['shooter_team_id'] or '-'} "
            f"#{result['shooter_number'] or '?'}"
        )
        draw = ImageDraw.Draw(sheet)
        draw.text((x0 + 4, y0 + tile[1] + 4), caption, fill=(255, 255, 255), font=font)
        if decode_index is None or decode_index not in frames:
            continue
        frame = frames[decode_index]
        bx = ball[decode_index]["box"]
        cx, cy = (bx[0] + bx[2]) // 2, (bx[1] + bx[3]) // 2
        left = min(max(cx - half[0], 0), width - 2 * half[0])
        top = min(max(cy - half[1], 0), height - 2 * half[1])
        crop = Image.fromarray(
            frame[top : top + 2 * half[1], left : left + 2 * half[0]]
        )
        scale = tile[0] / crop.width
        crop = crop.resize(tile)
        pen = ImageDraw.Draw(crop)

        def view(
            box: list[int], left: int = left, top: int = top, scale: float = scale
        ) -> list[float]:
            return [
                (box[0] - left) * scale, (box[1] - top) * scale,
                (box[2] - left) * scale, (box[3] - top) * scale,
            ]  # fmt: skip

        for alt in result["alternatives"]:
            pen.rectangle(view(alt["box_xyxy"]), outline=(255, 150, 0), width=2)
            pen.text(
                view(alt["box_xyxy"])[:2],
                f"{alt['holding_frames']}",
                fill=(255, 150, 0),
                font=font,
            )
        if result["shooter"] is not None:
            chosen = result["shooter"]
            pen.rectangle(view(chosen["box_xyxy"]), outline=(0, 230, 0), width=3)
            pen.text(
                view(chosen["box_xyxy"])[:2],
                f"{chosen['holding_frames']}",
                fill=(0, 230, 0),
                font=font,
            )
        pen.rectangle(view(bx), outline=(255, 255, 0), width=2)
        sheet.paste(crop, (x0, y0))
    sheet.save(path, quality=88)


def _classes(names: list[str]) -> str:
    return ", ".join(n.removeprefix("player-") for n in names) or "–"


def _render(payload: dict[str, Any]) -> str:
    config = payload["config"]
    lines = [
        "# Shooter attribution (TASK 029)",
        "",
        payload["disclaimer"],
        "",
        f"- Ball ascent found in the {config['window_sec']} s before the first "
        f"frame above the rim; holding = ball centre within "
        f"{config['max_distance']} box heights of the upper "
        f"{config['upper_share']:.0%} of a player box, counted from "
        f"{config['hold_margin_sec']} s before the ascent; the top holder wins "
        f"with ≥ {config['min_ratio']}× the frames of the next, else the only "
        f"close candidate with a shot class, else null",
        "",
        "| Shot | Decision | Ascent s | Reason | Shooter (track, frames, classes) | "
        "Team | Number (source) | Alternatives (track identity frames) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in payload["shots"]:
        shooter = r["shooter"]
        release = (
            "–" if r["ascent_start_sec"] is None else f"{r['ascent_start_sec']:.2f}"
        )
        lines.append(
            f"| {r['candidate_id']} | {r['decision']} | "
            f"{release} | "
            f"{r['reason']} | "
            + (
                "–"
                if shooter is None
                else f"{shooter['track_id']} ({shooter['holding_frames']}, "
                f"{_classes(shooter['shot_classes'])})"
            )
            + f" | {r['shooter_team_id'] or '–'} | {r['shooter_number'] or '–'}"
            + (f" ({r['number_source']})" if r["number_source"] else "")
            + " | "
            + (
                ", ".join(
                    f"{a['track_id']} {a['team_id'] or '?'}#{a['number'] or '?'} "
                    f"({a['holding_frames']})"
                    for a in r["alternatives"]
                )
                or "–"
            )
            + " |"
        )
    evaluation = payload["evaluation"]
    if evaluation is not None:
        lines += [
            "",
            "## Against the annotated shooters",
            "",
            f"- Team: {evaluation['team']}",
            f"- Number: {evaluation['number']}",
            "",
            "| Event | Shot | Annotated | Attributed | Team | Number |",
            "|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {r['event_id']} | {r['candidate_id'] or '–'} | "
            f"{r['truth_team_id']}#{r['truth_number'] or '?'} | "
            f"{r['team_id'] or '–'}#{r['number'] or '?'} | {r['team']} | "
            f"{r['number_outcome']} |"
            for r in evaluation["shots"]
        ]
    lines += [
        "",
        "`shooters.jpg`: last holding frame of the chosen (or best) holder; "
        "green chosen, orange other holders, numbers are holding frames.",
        "",
    ]
    return "\n".join(lines)
