"""Debug overlay video of a pipeline run (TASK 019).

For every segment of an ``events.json`` run, one MP4 of every native frame
showing what each stage decided:

* hoop box (TASK 011) — green, with its status; nothing when unknown;
* chosen ball (TASK 012) — orange when observed, yellow and ``INTERP`` when
  interpolated, with a trail of the last positions coloured the same way;
  other ``static`` tracks in purple (rejected false positives);
* candidate window (TASK 013) and rule decision with reasons (TASK 014),
  including ``not_a_shot`` candidates that never became events;
* event (TASK 015) with status, score and a highlighted ``ANCHOR`` moment;
* with the player stages: every tracked player in the team colour with the
  jersey number when known (``~`` when carried between readings, ``?`` when
  unknown), referees in grey, and the shooter highlighted up to the anchor.

The input chain is taken from ``events.json`` ``run.inputs`` and verified by
SHA-256; the video is a review aid (nominal frame rate, real source time
printed on every frame), not a highlight export.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
from pydantic import ValidationError

from basketvision.errors import BasketVisionError
from basketvision.events.schema import EventsManifest
from basketvision.utils.files import atomic_write_text, sha256_file
from basketvision.video.decode import iter_frames
from basketvision.video.overlay import OverlayWriter, even_size
from basketvision.video.sampling import FramePoint

HOOP = (40, 220, 90)
OBSERVED = (255, 140, 0)
INTERPOLATED = (255, 230, 0)
STATIC = (200, 60, 255)
DECISION_COLOURS = {
    "made": (60, 230, 90),
    "missed": (255, 90, 80),
    "uncertain": (255, 210, 60),
    "not_a_shot": (170, 170, 170),
}
TEAMS = {"team_a": (230, 60, 60), "team_b": (60, 120, 255)}
REFEREE = (150, 150, 150)
SHOOTER = (255, 255, 255)
TRAIL = 25
ANCHOR_HALF_SEC = 0.15


class DebugVideoError(BasketVisionError):
    """Raised when the debug video cannot be rendered."""


def _verified_json(path: str, sha: str) -> dict[str, Any]:
    file = Path(path)
    if not file.is_file() or sha256_file(file) != sha:
        raise DebugVideoError(f"'{file}' is missing or changed since the run.")
    return json.loads(file.read_text(encoding="utf-8"))


def chains(events: EventsManifest) -> list[dict[str, Any]]:
    """Per segment: shots, candidates, hoop and ball data of the run."""
    by_name: dict[str, list[dict[str, Any]]] = {}
    for item in events.run.inputs:
        by_name.setdefault(Path(item.path).name, []).append(
            {"path": item.path, "sha256": item.sha256}
        )
    players = _players(by_name.get("shooters.json", []))
    result = []
    for shots_ref in by_name.get("shots.json", []):
        shots = _verified_json(shots_ref["path"], shots_ref["sha256"])
        inputs = shots["inputs"]
        candidates = _verified_json(
            inputs["candidates_path"], inputs["candidates_sha256"]
        )
        c_inputs = candidates["inputs"]
        result.append(
            {
                "segment": shots["segment"],
                "players": players,
                "shots": shots,
                "candidates": candidates,
                "hoop": _verified_json(
                    c_inputs["hoop_track_path"], c_inputs["hoop_track_sha256"]
                ),
                "ball": _verified_json(
                    c_inputs["ball_tracks_path"], c_inputs["ball_tracks_sha256"]
                ),
            }
        )
    if not result:
        raise DebugVideoError("events.json lists no shots.json input.")
    return result


def _players(shooter_refs: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    """Tracked people per decode index, from the points the shooters were
    chosen from; empty when the run has no player stages."""
    by_index: dict[int, list[dict[str, Any]]] = {}
    for ref in shooter_refs:
        inputs = _verified_json(ref["path"], ref["sha256"])["inputs"]
        tracked = _verified_json(
            inputs["tracked_points_path"], inputs["tracked_points_sha256"]
        )
        fields = tracked["point_fields"]
        for track in tracked["tracks"]:
            for values in track["points"]:
                point = dict(zip(fields, values, strict=True))
                by_index.setdefault(point["decode_index"], []).append(
                    {**point, "track_id": track["track_id"]}
                )
    return by_index


def player_tag(player: dict[str, Any]) -> str:
    """``A 2``, ``~A 2`` (carried), ``A ?`` (number unknown) or ``REF``."""
    if player["team_id"] == "referee":
        return "REF"
    team = player["team_id"].removeprefix("team_").upper()
    carried = "~" if player["status"] == "carried" else ""
    return f"{carried}{team} {player['number'] or '?'}"


def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def frame_annotations(
    chain: dict[str, Any], events: EventsManifest
) -> list[dict[str, Any]]:
    """Everything to draw, per frame of the segment (pure, testable)."""
    ball = chain["ball"]
    hoop_by_index = {f["decode_index"]: f for f in chain["hoop"]["frames"]}
    static_by_position: dict[int, list[list[float]]] = {}
    for track in ball.get("tracks", []):
        if track["class"] == "static":
            for point in track["points"]:
                static_by_position.setdefault(point["position"], []).append(
                    point["box"]
                )
    shots = {s["candidate_id"]: s for s in chain["shots"]["shots"]}
    segment_id = chain["segment"]["id"]
    seg_events = [e for e in events.events if e.segment_id == segment_id]
    annotations = []
    for position, frame in enumerate(ball["frames"]):
        t = frame["source_time_sec"]
        hoop = hoop_by_index.get(frame["decode_index"], {})
        shot = next(
            (s for s in shots.values() if s["start_sec"] <= t < s["end_sec"]), None
        )
        event = next(
            (e for e in seg_events if e.clip.start_sec <= t <= e.clip.end_sec), None
        )
        annotations.append(
            {
                "decode_index": frame["decode_index"],
                "time_sec": t,
                "hoop_box": hoop.get("box"),
                "hoop_status": hoop.get("status", "unknown"),
                "ball_box": frame["box"],
                "ball_status": frame["status"],
                "static_boxes": static_by_position.get(position, []),
                # People without a team (staff, public, unclear) are not drawn.
                "players": [
                    p
                    for p in chain.get("players", {}).get(frame["decode_index"], [])
                    if p["team_id"] is not None
                ],
                "shooter_track": event.shooter.track_id
                if event is not None
                and event.shooter is not None
                and t <= event.anchor_sec
                else None,
                "shot": shot,
                "event": event,
                "at_anchor": event is not None
                and abs(t - event.anchor_sec) <= ANCHOR_HALF_SEC,
            }
        )
    return annotations


def _box(value: Any, scale: float) -> list[float]:
    if isinstance(value, dict):
        value = [value["x1"], value["y1"], value["x2"], value["y2"]]
    return [v * scale for v in value]


def draw_frame(
    base: Image.Image,
    scale: float,
    item: dict[str, Any],
    trail: list[tuple[float, float, str]],
    segment_id: str,
) -> Image.Image:
    canvas = base.copy()
    draw = ImageDraw.Draw(canvas)
    small, font = _font(13), _font(16)
    for player in item["players"]:
        box = _box(player["box_xyxy"], scale)
        colour = TEAMS.get(player["team_id"], REFEREE)
        tag = player_tag(player)
        if player["track_id"] == item["shooter_track"]:
            draw.rectangle(
                (box[0] - 4, box[1] - 4, box[2] + 4, box[3] + 4),
                outline=SHOOTER, width=3,
            )  # fmt: skip
            tag = f"SHOOTER {tag}"
        draw.rectangle(box, outline=colour, width=2)
        width = draw.textlength(tag, font=small) + 6
        draw.rectangle((box[0], box[1] - 17, box[0] + width, box[1]), fill=colour)
        draw.text((box[0] + 3, box[1] - 16), tag, fill=(255, 255, 255), font=small)
    if item["hoop_box"] is not None:
        box = _box(item["hoop_box"], scale)
        draw.rectangle(box, outline=HOOP, width=2)
        draw.text(
            (box[0], box[3] + 2), f"hoop {item['hoop_status']}", fill=HOOP, font=small
        )
    for static in item["static_boxes"]:
        draw.rectangle(_box(static, scale), outline=STATIC, width=1)
    for (x0, y0, s0), (x1, y1, _) in pairwise(trail):
        draw.line(
            (x0, y0, x1, y1),
            fill=OBSERVED if s0 == "observed" else INTERPOLATED,
            width=2,
        )
    if item["ball_box"] is not None:
        box = _box(item["ball_box"], scale)
        interpolated = item["ball_status"] == "interpolated"
        colour = INTERPOLATED if interpolated else OBSERVED
        draw.rectangle(box, outline=colour, width=3)
        if interpolated:
            draw.text((box[0], box[1] - 15), "INTERP", fill=colour, font=small)

    lines = [
        (
            f"{segment_id}  source {item['time_sec']:8.3f} s   "
            f"ball {item['ball_status']}"
            f"   hoop {item['hoop_status']}",
            (255, 255, 255),
        )
    ]
    shot = item["shot"]
    if shot is not None:
        decision = shot["decision"]
        score = "" if shot["score"] is None else f" {shot['score']:.2f}"
        lines.append(
            (
                f"{shot['candidate_id']} "
                f"[{shot['start_sec']:.1f}-{shot['end_sec']:.1f} s] "
                f"rules: {decision.upper()}{score}  ({', '.join(shot['reasons'])})",
                DECISION_COLOURS[decision],
            )
        )
    event = item["event"]
    if event is not None:
        text = (
            f"{event.id} {event.status.value.upper()}  anchor {event.anchor_sec:.2f} s"
        )
        if event.shooter is not None:
            team = event.shooter.team_id
            number = event.shooter.jersey_number or "?"
            text += (
                "   shooter unknown"
                if team is None
                else f"   shooter {team.removeprefix('team_').upper()} {number}"
            )
        if item["at_anchor"]:
            text += f"  <<< ANCHOR ({event.anchor_type.value})"
        lines.append((text, DECISION_COLOURS[event.status.value]))
    height = 8 + 22 * len(lines)
    draw.rectangle((0, 0, canvas.width, height), fill=(0, 0, 0))
    for row, (text, colour) in enumerate(lines):
        draw.text((6, 4 + 22 * row), text, fill=colour, font=font)
    if item["at_anchor"]:
        draw.rectangle(
            (1, 1, canvas.width - 2, canvas.height - 2),
            outline=DECISION_COLOURS[event.status.value],
            width=6,
        )
    return canvas


def render_debug_videos(
    events_path: str | Path,
    output_directory: str | Path,
    *,
    width_px: int = 1280,
    progress: Callable[[str], None] | None = None,
) -> Path:
    destination = Path(output_directory)
    if destination.exists():
        raise DebugVideoError(
            f"Output already exists; refusing to overwrite: '{destination}'."
        )
    events_file = Path(events_path)
    try:
        events = EventsManifest.model_validate_json(events_file.read_text("utf-8"))
    except (OSError, ValidationError) as exc:
        raise DebugVideoError(f"Unable to load events: {exc}") from exc
    segment_chains = chains(events)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    try:
        videos = []
        for chain in segment_chains:
            source = chain["ball"]["inputs"]["source_video"]
            frame_w, frame_h = source["frame_width_px"], source["frame_height_px"]
            scale = width_px / frame_w
            size = (even_size(width_px), even_size(frame_h * scale))
            scale = size[0] / frame_w
            annotations = frame_annotations(chain, events)
            points = [
                FramePoint(a["decode_index"], None, a["time_sec"], a["time_sec"])
                for a in annotations
            ]
            span = points[-1].source_time_sec - points[0].source_time_sec
            fps = (len(points) - 1) / span if span > 0 else 1.0
            name = f"debug_{chain['segment']['id']}.mp4"
            if progress is not None:
                progress(f"rendering {name} ({len(points)} frames)")
            writer = OverlayWriter(staging / name, *size, fps)
            trail: list[tuple[float, float, str]] = []
            try:
                for (_, frame), item in zip(
                    iter_frames(
                        source["path"], points, width_px=frame_w, height_px=frame_h
                    ),
                    annotations,
                    strict=True,
                ):
                    if item["ball_box"] is None:
                        trail = []
                    else:
                        b = _box(item["ball_box"], scale)
                        trail = [
                            *trail,
                            ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, item["ball_status"]),
                        ][-TRAIL:]
                    base = Image.fromarray(frame).resize(
                        size, Image.Resampling.BILINEAR
                    )
                    writer.write(
                        draw_frame(base, scale, item, trail, chain["segment"]["id"])
                    )
            finally:
                writer.close()
            videos.append(
                {
                    "segment": chain["segment"],
                    "path": name,
                    "frames": len(points),
                    "first_frame_source_sec": points[0].source_time_sec,
                    "nominal_fps": round(fps, 3),
                }
            )
        manifest = {
            "schema_version": "1.0",
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "events_path": events_file.as_posix(),
            "events_sha256": sha256_file(events_file),
            "events_run_id": events.run.id,
            "legend": {
                "hoop": "green box with status",
                "ball_observed": "orange box and trail",
                "ball_interpolated": "yellow box (INTERP) and trail",
                "static_tracks": "purple boxes (rejected false positives)",
                "players": "team colour and number; ~ carried, ? unknown, REF referee",
                "shooter": "white double box until the anchor",
                "header": "source time, candidate rule decision, event and ANCHOR",
            },
            "videos": videos,
        }
        atomic_write_text(
            staging / "debug_manifest.json", json.dumps(manifest, indent=1) + "\n"
        )
        os.replace(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination
