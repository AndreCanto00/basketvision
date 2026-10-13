"""Run candidate shot window detection on one segment (TASK 013).

Inputs are the TASK 011 ``hoop_track.json`` and TASK 012 ``ball_tracks.json``
of the same segment; the ground truth is used only to report which annotated
shots the windows cover. Outputs, staged and moved into place at the end:
``candidates.json``, ``report.md``, ``timeline.png`` and, unless disabled, one
review clip per candidate under ``clips/``.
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

from basketvision.annotation.schema import GroundTruthManifest
from basketvision.errors import BasketVisionError
from basketvision.events.shot_candidates import (
    FrameState,
    ShotCandidatesConfig,
    find_candidates,
    load_shot_candidates_config,
    match_ground_truth,
)
from basketvision.utils.files import atomic_write_text, sha256_file
from basketvision.video.decode import iter_frames
from basketvision.video.overlay import OverlayWriter, even_size
from basketvision.video.sampling import read_frame_timeline

_HOOP_COLOUR = (40, 220, 90)
_BALL_COLOURS = {"observed": (255, 140, 0), "interpolated": (255, 230, 0)}
_WINDOW_COLOUR = (225, 235, 255)
_UNCERTAIN_COLOUR = (255, 228, 225)


class ShotCandidatesError(BasketVisionError):
    """Raised when candidate detection cannot run on the given inputs."""


def load_json_file(path: Path, what: str) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ShotCandidatesError(f"Unable to read {what} '{path}': {exc}") from exc


def join_tracks(hoop: dict[str, Any], ball: dict[str, Any]) -> list[FrameState]:
    """One FrameState per frame present in both inputs, in time order."""
    hoop_id = hoop["inputs"]["source_video"]["id"]
    ball_id = ball["inputs"]["source_video"]["id"]
    if hoop_id != ball_id:
        raise ShotCandidatesError("Hoop and ball tracks come from different videos.")
    if hoop["segment"]["id"] != ball["segment"]["id"]:
        raise ShotCandidatesError("Hoop and ball tracks cover different segments.")
    hoop_by_index = {f["decode_index"]: f for f in hoop["frames"]}
    frames = []
    for b in ball["frames"]:
        h = hoop_by_index.get(b["decode_index"])
        if h is None:
            raise ShotCandidatesError(
                f"Frame {b['decode_index']} is missing from the hoop track."
            )
        hb = h["box"]
        frames.append(
            FrameState(
                decode_index=b["decode_index"],
                time_sec=b["source_time_sec"],
                hoop_status=h["status"],
                hoop_box=None
                if hb is None
                else (hb["x1"], hb["y1"], hb["x2"], hb["y2"]),
                hoop_side=h["side"],
                ball_status=b["status"],
                ball_box=None if b["box"] is None else tuple(b["box"]),
                ball_track_id=b["track_id"],
            )
        )
    if len(frames) != len(hoop["frames"]):
        raise ShotCandidatesError("Hoop and ball tracks have different frames.")
    return frames


def annotated_events(
    ground_truth_path: Path | None, source_id: str, segment_id: str
) -> tuple[list[dict[str, Any]], str | None]:
    if ground_truth_path is None or not ground_truth_path.exists():
        return [], None
    try:
        manifest = GroundTruthManifest.model_validate_json(
            ground_truth_path.read_text(encoding="utf-8")
        )
    except (OSError, ValidationError) as exc:
        raise ShotCandidatesError(f"Unable to load ground truth: {exc}") from exc
    if manifest.source_video.id != source_id:
        raise ShotCandidatesError("The ground truth belongs to a different video.")
    events = [
        {
            "event_id": a.event_id,
            "label": str(getattr(a.label, "value", a.label)),
            "shot_release_sec": a.shot_release_sec,
            "rim_crossing_sec": a.rim_crossing_sec,
            "anchor_sec": a.anchor_sec,
        }
        for a in manifest.annotations
        if a.segment_id == segment_id
    ]
    return events, sha256_file(ground_truth_path)


# --- drawing -----------------------------------------------------------------


def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def render_timeline(
    result: dict[str, Any],
    events: list[dict[str, Any]],
    config: ShotCandidatesConfig,
    start_sec: float,
    end_sec: float,
    path: Path,
    *,
    width_px: int = 1600,
) -> None:
    """Ball–rim distance over time with candidate windows and annotated shots."""
    height, left, top, bottom = 300, 50, 40, 250
    max_widths = 8.0
    image = Image.new("RGB", (width_px, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    font = _font(13)
    span = max(end_sec - start_sec, 1e-9)

    def x_of(t: float) -> float:
        return left + (t - start_sec) / span * (width_px - left - 10)

    def y_of(widths: float) -> float:
        return top + min(widths, max_widths) / max_widths * (bottom - top)

    for candidate in result["candidates"]:
        colour = _UNCERTAIN_COLOUR if candidate["uncertain"] else _WINDOW_COLOUR
        x1, x2 = x_of(candidate["start_sec"]), x_of(candidate["end_sec"])
        draw.rectangle((x1, top, x2, bottom), fill=colour)
        draw.text(
            (x1 + 2, top + 2),
            candidate["candidate_id"][-4:],
            fill=(40, 60, 160),
            font=font,
        )
    for value in (config.near_radius_widths, config.approach_radius_widths):
        draw.line((left, y_of(value), width_px - 10, y_of(value)), fill=(200, 200, 200))
        draw.text((4, y_of(value) - 7), f"{value:g} w", fill=(120, 120, 120), font=font)
    for frame in result["frames"]:
        offset = frame["offset_widths"]
        if offset is None:
            continue
        distance = (offset[0] ** 2 + offset[1] ** 2) ** 0.5
        colour = (30, 90, 200) if offset[1] < 0 else (120, 120, 120)
        if frame["triggers"]:
            colour = (220, 60, 60)
        x, y = x_of(frame["source_time_sec"]), y_of(distance)
        draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=colour)
    for event in events:
        for key, colour in (
            ("shot_release_sec", (0, 150, 0)),
            ("anchor_sec", (0, 0, 0)),
        ):
            if event.get(key) is not None:
                x = x_of(event[key])
                draw.line((x, top - 8, x, bottom), fill=colour, width=2)
        draw.text(
            (x_of(event["anchor_sec"]) + 3, top - 14),
            f"{event['event_id']} {event['label']}",
            fill=(0, 0, 0),
            font=font,
        )
    for second in range(int(start_sec) + 1, int(end_sec) + 1, 5):
        x = x_of(second)
        draw.line((x, bottom, x, bottom + 4), fill=(0, 0, 0))
        draw.text((x - 8, bottom + 8), f"{second}s", fill=(0, 0, 0), font=font)
    draw.text(
        (left, 6),
        "ball-rim distance (rim widths, capped at 8): blue above rim, grey below, red "
        "triggered | shaded: candidate windows (pink: uncertain) | green/black "
        "lines: annotated release / anchor",
        fill=(0, 0, 0),
        font=font,
    )
    image.save(path)


def render_candidate_clips(
    source_path: Path,
    frame_size: tuple[int, int],
    states: list[FrameState],
    result: dict[str, Any],
    width_px: int,
    directory: Path,
    *,
    titles: dict[str, str] | None = None,
) -> list[str]:
    """One clip per candidate; ``titles`` adds a third header line per clip."""
    candidates = result["candidates"]
    if not candidates:
        return []
    directory.mkdir()
    _, _, timeline = read_frame_timeline(source_path, ffprobe_executable="ffprobe")
    by_index = {p.decode_index: p for p in timeline}
    scale = width_px / frame_size[0]
    size = (even_size(width_px), even_size(frame_size[1] * scale))
    scale = size[0] / frame_size[0]
    state_by_index = {s.decode_index: (i, s) for i, s in enumerate(states)}
    selected = []
    owner: dict[int, int] = {}
    for number, candidate in enumerate(candidates):
        for state in states:
            if candidate["start_sec"] <= state.time_sec < candidate["end_sec"]:
                selected.append(by_index[state.decode_index])
                owner[state.decode_index] = number
    font = _font(15)
    paths: list[str] = []
    writer: OverlayWriter | None = None
    current = -1
    try:
        for point, frame in iter_frames(
            source_path, selected, width_px=frame_size[0], height_px=frame_size[1]
        ):
            number = owner[point.decode_index]
            if number != current:
                if writer is not None:
                    writer.close()
                candidate = candidates[number]
                name = f"{candidate['candidate_id']}.mp4"
                count = sum(1 for v in owner.values() if v == number)
                duration = max(candidate["end_sec"] - candidate["start_sec"], 1e-3)
                writer = OverlayWriter(
                    directory / name, *size, max(1.0, count / duration)
                )
                paths.append(f"clips/{name}")
                current = number
            position, state = state_by_index[point.decode_index]
            record = result["frames"][position]
            image = Image.fromarray(frame).resize(size, Image.Resampling.BILINEAR)
            draw = ImageDraw.Draw(image)
            if state.hoop_box is not None:
                draw.rectangle(
                    [v * scale for v in state.hoop_box], outline=_HOOP_COLOUR, width=2
                )
            if state.ball_box is not None:
                draw.rectangle(
                    [v * scale for v in state.ball_box],
                    outline=_BALL_COLOURS[state.ball_status],
                    width=3,
                )
            candidate = candidates[current]
            title = (titles or {}).get(candidate["candidate_id"])
            draw.rectangle((0, 0, size[0], 68 if title else 46), fill=(0, 0, 0))
            if title:
                draw.text((6, 45), title, fill=(120, 230, 255), font=font)
            draw.text(
                (6, 3),
                f"{candidate['candidate_id']}  source {state.time_sec:8.3f} s  "
                f"ball {state.ball_status}  hoop {state.hoop_status}",
                fill="white",
                font=font,
            )
            offset = record["offset_widths"]
            text = "no ball-rim distance"
            if offset is not None:
                distance = (offset[0] ** 2 + offset[1] ** 2) ** 0.5
                where = "above" if offset[1] < 0 else "below"
                text = f"distance {distance:.2f} rim widths, {where} rim"
            if record["triggers"]:
                text += "  TRIGGER: " + ", ".join(record["triggers"])
            draw.text((6, 24), text, fill=(255, 200, 80), font=font)
            assert writer is not None
            writer.write(image)
    finally:
        if writer is not None:
            writer.close()
    return paths


def _render_report(payload: dict[str, Any]) -> str:
    seg = payload["segment"]
    candidates = payload["candidates"]
    match = payload["ground_truth_match"]
    lines = [
        f"# Shot candidates — {seg['id']}",
        "",
        f"Generated {payload['created_at_utc']} with `{payload['config_path']}`. "
        f"Segment {seg['start_sec']:.3f}–{seg['end_sec']:.3f} s. Recall-oriented "
        "windows; no made/missed decision. Distances in rim widths.",
        "",
        "## Candidates",
        "",
        "| Candidate | Window (s) | Triggers | Closest approach | Ball above / below "
        "rim | Ball observed / interp. / missing | Hoop | Uncertain | Event |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    by_candidate: dict[str, list[str]] = {}
    for row in match["events"]:
        for c in row["candidates"]:
            by_candidate.setdefault(c, []).append(row["event_id"])
    for c in candidates:
        ball = c["ball_seconds"]
        closest = (
            "–"
            if c["closest_approach_sec"] is None
            else f"{c['closest_distance_widths']:.2f} w at "
            f"{c['closest_approach_sec']:.2f} s"
        )
        lines.append(
            f"| {c['candidate_id']} | {c['start_sec']:.2f}–{c['end_sec']:.2f} | "
            f"{', '.join(f'{k} {v}' for k, v in c['triggers'].items())} | {closest} | "
            f"{c['ball_above_rim_sec']:.2f} / {c['ball_below_rim_sec']:.2f} s | "
            f"{ball.get('observed', 0):.2f} / {ball.get('interpolated', 0):.2f} / "
            f"{ball.get('missing', 0):.2f} s | {c['hoop_side'] or '–'} | "
            f"{', '.join(c['uncertain_reasons']) or 'no'} | "
            f"{', '.join(by_candidate.get(c['candidate_id'], [])) or '–'} |"
        )
    lines += [
        "",
        "## Annotated shots",
        "",
        f"Covered when a window overlaps [release, rim crossing or anchor] ± "
        f"{match['tolerance_sec']:g} s (annotations are at whole seconds). With "
        "only the annotated shots of one pilot segment, these counts are examples, "
        "not rates.",
        "",
        "| Event | Label | Interval (s) | Candidates |",
        "|---|---|---|---|",
    ]
    for row in match["events"]:
        a, b = row["interval_sec"]
        lines.append(
            f"| {row['event_id']} | {row['label']} | {a:g}–{b:g} | "
            f"{', '.join(row['candidates']) or 'NOT COVERED'} |"
        )
    lines += [
        "",
        f"- Events covered: {match['events_covered']} of {len(match['events'])}.",
        f"- Candidates without an annotated event: "
        f"{len(match['candidates_without_event'])} of {len(candidates)} "
        f"({', '.join(match['candidates_without_event']) or 'none'}). They need "
        "visual review: an unannotated shot, a pass or rebound near the rim, or a "
        "false trigger.",
        f"- Segment time inside candidate windows: "
        f"{payload['summary']['candidate_seconds']:.2f} s of "
        f"{payload['summary']['segment_seconds']:.2f} s.",
        f"- Time when no ball–rim distance can be measured (hoop or ball missing): "
        f"{payload['summary']['unmeasurable_seconds']:.2f} s — no candidate can "
        "start there.",
    ]
    return "\n".join(lines) + "\n"


def run_shot_candidates(
    hoop_track_path: str | Path,
    ball_tracks_path: str | Path,
    output_directory: str | Path,
    *,
    config_path: str | Path,
    ground_truth_path: str | Path | None,
    write_clips: bool = True,
    progress: Callable[[str], None] | None = None,
) -> Path:
    destination = Path(output_directory)
    if destination.exists():
        raise ShotCandidatesError(
            f"Output already exists; refusing to overwrite: '{destination}'."
        )
    config = load_shot_candidates_config(config_path)
    hoop_file, ball_file = Path(hoop_track_path), Path(ball_tracks_path)
    hoop = load_json_file(hoop_file, "hoop track")
    ball = load_json_file(ball_file, "ball tracks")
    states = join_tracks(hoop, ball)
    segment = ball["segment"]
    source = ball["inputs"]["source_video"]
    gt_path = None if ground_truth_path is None else Path(ground_truth_path)
    events, gt_sha = annotated_events(gt_path, source["id"], segment["id"])

    result = find_candidates(
        states, config, start_sec=segment["start_sec"], end_sec=segment["end_sec"]
    )
    match = match_ground_truth(result["candidates"], events, config.match_tolerance_sec)
    times = [s.time_sec for s in states] + [segment["end_sec"]]
    unmeasurable = sum(
        b - a
        for (a, b), frame in zip(pairwise(times), result["frames"], strict=True)
        if frame["offset_widths"] is None
    )
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "config_path": str(config_path),
        "config": config.model_dump(mode="json"),
        "inputs": {
            "hoop_track_path": hoop_file.as_posix(),
            "hoop_track_sha256": sha256_file(hoop_file),
            "ball_tracks_path": ball_file.as_posix(),
            "ball_tracks_sha256": sha256_file(ball_file),
            "ground_truth_path": None if gt_sha is None else gt_path.as_posix(),  # type: ignore[union-attr]
            "ground_truth_sha256": gt_sha,
            "source_video": source,
        },
        "segment": segment,
        "summary": {
            "candidates": len(result["candidates"]),
            "uncertain_candidates": sum(
                1 for c in result["candidates"] if c["uncertain"]
            ),
            "candidate_seconds": round(
                sum(c["end_sec"] - c["start_sec"] for c in result["candidates"]), 3
            ),
            "segment_seconds": round(segment["end_sec"] - segment["start_sec"], 3),
            "unmeasurable_seconds": round(unmeasurable, 3),
        },
        "ground_truth_match": match,
        "candidates": result["candidates"],
        "frames": result["frames"],
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    try:
        render_timeline(
            result, events, config, segment["start_sec"], segment["end_sec"],
            staging / "timeline.png",
        )  # fmt: skip
        if write_clips:
            if progress is not None:
                progress(f"rendering {len(result['candidates'])} candidate clips")
            clips = render_candidate_clips(
                Path(source["path"]),
                (source["frame_width_px"], source["frame_height_px"]),
                states,
                result,
                config.clip_width_px,
                staging / "clips",
            )
            for candidate, clip in zip(result["candidates"], clips, strict=True):
                candidate["clip"] = clip
        atomic_write_text(
            staging / "candidates.json", json.dumps(payload, indent=1) + "\n"
        )
        atomic_write_text(staging / "report.md", _render_report(payload))
        os.replace(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination
