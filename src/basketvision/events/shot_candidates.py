"""Recall-oriented candidate shot windows from ball–hoop geometry (TASK 013).

Pure functions over per-frame joined records; no video access and no
made/missed decision (that is TASK 014).

Per frame, when both the hoop box (TASK 011: ``annotated`` / ``propagated``)
and a ball box (TASK 012: ``observed`` / ``interpolated``) exist, the ball
centre is expressed relative to the rim reference point in **rim widths**
(``dx`` right, ``dy`` down). A frame triggers when:

* ``near_rim`` — distance ≤ ``near_radius_widths``;
* ``approach_from_above`` — ball above the rim, distance ≤
  ``approach_radius_widths`` and at least ``approach_min_drop_widths`` closer
  than ``approach_lookback_sec`` earlier;
* ``lost_near_rim`` / ``found_near_rim`` — the last ball box before (first
  after) a missing stretch of at least ``lost_min_missing_sec`` is within
  ``lost_radius_widths``: the ball may be hidden by the rim, net or players.

Triggered frames closer than ``merge_gap_sec`` form one window (temporal
de-duplication), padded by ``pre_sec`` / ``post_sec`` and clipped to the run;
where the padding of two windows would overlap, the boundary is set halfway
between their trigger groups, so windows never overlap. Each window carries
its evidence and is flagged ``uncertain`` when the ball or the hoop position
is missing for too much of it.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, ValidationError

from basketvision.config import ConfigError, StrictConfig

DEFAULT_SHOT_CANDIDATES_CONFIG = Path("configs/shot_candidates.yaml")


class ShotCandidatesConfig(StrictConfig):
    schema_version: Literal["1.0"]
    rim_y_fraction: float = Field(ge=0, le=1)
    near_radius_widths: float = Field(gt=0)
    approach_radius_widths: float = Field(gt=0)
    approach_lookback_sec: float = Field(gt=0)
    approach_min_drop_widths: float = Field(ge=0)
    lost_radius_widths: float = Field(gt=0)
    lost_min_missing_sec: float = Field(gt=0)
    merge_gap_sec: float = Field(ge=0)
    pre_sec: float = Field(ge=0)
    post_sec: float = Field(ge=0)
    uncertain_ball_missing_fraction: float = Field(ge=0, le=1)
    uncertain_hoop_unknown_fraction: float = Field(ge=0, le=1)
    match_tolerance_sec: float = Field(ge=0)
    clip_width_px: int = Field(gt=0)


def load_shot_candidates_config(path: str | Path) -> ShotCandidatesConfig:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return ShotCandidatesConfig.model_validate(payload)
    except OSError as exc:
        raise ConfigError(f"Unable to read '{config_path}': {exc}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(
            f"Invalid shot candidates config '{config_path}': {exc}"
        ) from exc


class Trigger(StrEnum):
    NEAR_RIM = "near_rim"
    APPROACH_FROM_ABOVE = "approach_from_above"
    LOST_NEAR_RIM = "lost_near_rim"
    FOUND_NEAR_RIM = "found_near_rim"


Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class FrameState:
    """One native frame: hoop and ball state from TASKS 011 and 012."""

    decode_index: int
    time_sec: float
    hoop_status: str  # annotated | propagated | not_visible | unknown
    hoop_box: Box | None
    hoop_side: str | None
    ball_status: str  # observed | interpolated | missing
    ball_box: Box | None
    ball_track_id: int | None = None


def rim_offset(
    frame: FrameState, config: ShotCandidatesConfig
) -> tuple[float, float] | None:
    """Ball centre minus rim point, in rim widths (dx right, dy down)."""
    if frame.hoop_box is None or frame.ball_box is None:
        return None
    hx1, hy1, hx2, hy2 = frame.hoop_box
    width = hx2 - hx1
    if width <= 0:
        return None
    rim_x = (hx1 + hx2) / 2
    rim_y = hy1 + config.rim_y_fraction * (hy2 - hy1)
    bx = (frame.ball_box[0] + frame.ball_box[2]) / 2
    by = (frame.ball_box[1] + frame.ball_box[3]) / 2
    return ((bx - rim_x) / width, (by - rim_y) / width)


def frame_triggers(
    frames: Sequence[FrameState], config: ShotCandidatesConfig
) -> tuple[list[tuple[float, float] | None], list[set[Trigger]]]:
    offsets = [rim_offset(f, config) for f in frames]
    distances = [None if o is None else math.hypot(*o) for o in offsets]
    triggers: list[set[Trigger]] = [set() for _ in frames]
    for i, frame in enumerate(frames):
        distance = distances[i]
        if distance is None:
            continue
        if distance <= config.near_radius_widths:
            triggers[i].add(Trigger.NEAR_RIM)
        offset = offsets[i]
        assert offset is not None
        if offset[1] >= 0 or distance > config.approach_radius_widths:
            continue
        # Latest measured frame at least ``approach_lookback_sec`` earlier, but
        # not older than twice that (otherwise there is nothing to compare).
        target = frame.time_sec - config.approach_lookback_sec
        oldest = frame.time_sec - 2 * config.approach_lookback_sec
        j = i - 1
        while j >= 0 and frames[j].time_sec >= oldest - 1e-9:
            earlier = distances[j]
            if frames[j].time_sec <= target + 1e-9 and earlier is not None:
                if earlier - distance >= config.approach_min_drop_widths:
                    triggers[i].add(Trigger.APPROACH_FROM_ABOVE)
                break
            j -= 1

    # Missing stretches of the ball; the distance at their ends needs the hoop.
    i = 0
    while i < len(frames):
        if frames[i].ball_box is not None:
            i += 1
            continue
        start = i
        while i < len(frames) and frames[i].ball_box is None:
            i += 1
        before, after = start - 1, i
        begin = frames[before].time_sec if before >= 0 else frames[start].time_sec
        end = frames[after].time_sec if after < len(frames) else frames[-1].time_sec
        if end - begin < config.lost_min_missing_sec:
            continue

        def close(index: int) -> bool:
            value = distances[index] if 0 <= index < len(frames) else None
            return value is not None and value <= config.lost_radius_widths

        if close(before):
            triggers[before].add(Trigger.LOST_NEAR_RIM)
        if close(after):
            triggers[after].add(Trigger.FOUND_NEAR_RIM)
    return offsets, triggers


def _durations(frames: Sequence[FrameState], end_sec: float) -> list[float]:
    times = [f.time_sec for f in frames]
    return [b - a for a, b in pairwise(times)] + [max(0.0, end_sec - times[-1])]


def find_candidates(
    frames: Sequence[FrameState],
    config: ShotCandidatesConfig,
    *,
    start_sec: float,
    end_sec: float,
) -> dict[str, Any]:
    """Candidate windows with evidence, plus per-frame geometry for review."""
    if any(b.time_sec <= a.time_sec for a, b in pairwise(frames)):
        raise ValueError("frames must be in strictly increasing time order")
    if not frames:
        return {"candidates": [], "frames": []}
    offsets, triggers = frame_triggers(frames, config)
    triggered = [i for i, t in enumerate(triggers) if t]

    # Group triggered frames, then pad and merge overlapping windows.
    groups: list[list[int]] = []
    for i in triggered:
        if groups and (
            frames[i].time_sec - frames[groups[-1][-1]].time_sec <= config.merge_gap_sec
        ):
            groups[-1].append(i)
        else:
            groups.append([i])
    windows: list[dict[str, Any]] = []
    for group in groups:
        lo = max(start_sec, frames[group[0]].time_sec - config.pre_sec)
        hi = min(end_sec, frames[group[-1]].time_sec + config.post_sec)
        if windows and lo < windows[-1]["end_sec"]:
            # Distinct trigger groups stay distinct candidates: split the
            # overlapping padding halfway between the two groups.
            previous_last = frames[windows[-1]["triggered"][-1]].time_sec
            split = (previous_last + frames[group[0]].time_sec) / 2
            windows[-1]["end_sec"] = split
            lo = split
        windows.append({"start_sec": lo, "end_sec": hi, "triggered": list(group)})

    durations = _durations(frames, end_sec)
    candidates: list[dict[str, Any]] = []
    for number, window in enumerate(windows, start=1):
        inside = [
            i
            for i, f in enumerate(frames)
            if window["start_sec"] <= f.time_sec < window["end_sec"]
        ]
        length = sum(durations[i] for i in inside) or 1e-9
        ball: Counter[str] = Counter()
        hoop: Counter[str] = Counter()
        for i in inside:
            ball[frames[i].ball_status] += durations[i]
            hoop[frames[i].hoop_status] += durations[i]
        trigger_counts: Counter[str] = Counter(
            t.value for i in window["triggered"] for t in triggers[i]
        )
        measured = [i for i in inside if offsets[i] is not None]
        closest = min(
            measured,
            key=lambda i: math.hypot(*offsets[i]),  # type: ignore[arg-type]
            default=None,
        )
        above = sum(
            durations[i]
            for i in measured
            if offsets[i][1] < 0  # type: ignore[index]
        )
        below = sum(
            durations[i]
            for i in measured
            if offsets[i][1] >= 0  # type: ignore[index]
        )
        missing_fraction = ball["missing"] / length
        hoop_unknown_fraction = (hoop["unknown"] + hoop["not_visible"]) / length
        reasons = []
        if missing_fraction > config.uncertain_ball_missing_fraction:
            reasons.append("ball_missing")
        if hoop_unknown_fraction > config.uncertain_hoop_unknown_fraction:
            reasons.append("hoop_unknown")
        sides = Counter(frames[i].hoop_side for i in inside if frames[i].hoop_side)
        tracks = sorted(
            {frames[i].ball_track_id for i in inside if frames[i].ball_track_id}
        )
        candidates.append(
            {
                "candidate_id": f"cand_{number:04d}",
                "start_sec": round(window["start_sec"], 3),
                "end_sec": round(window["end_sec"], 3),
                "first_trigger_sec": frames[window["triggered"][0]].time_sec,
                "last_trigger_sec": frames[window["triggered"][-1]].time_sec,
                "triggers": dict(trigger_counts.most_common()),
                "closest_approach_sec": None
                if closest is None
                else frames[closest].time_sec,
                "closest_distance_widths": None
                if closest is None
                else round(math.hypot(*offsets[closest]), 3),  # type: ignore[arg-type]
                "ball_above_rim_sec": round(above, 3),
                "ball_below_rim_sec": round(below, 3),
                "ball_seconds": {k: round(v, 3) for k, v in ball.items()},
                "hoop_seconds": {k: round(v, 3) for k, v in hoop.items()},
                "hoop_side": sides.most_common(1)[0][0] if sides else None,
                "ball_tracks": tracks,
                "uncertain": bool(reasons),
                "uncertain_reasons": reasons,
            }
        )

    per_frame = [
        {
            "decode_index": f.decode_index,
            "source_time_sec": f.time_sec,
            "offset_widths": None
            if offsets[i] is None
            else [round(offsets[i][0], 3), round(offsets[i][1], 3)],  # type: ignore[index]
            "triggers": sorted(t.value for t in triggers[i]),
        }
        for i, f in enumerate(frames)
    ]
    return {"candidates": candidates, "frames": per_frame}


def match_ground_truth(
    candidates: list[dict[str, Any]],
    events: list[dict[str, Any]],
    tolerance_sec: float,
) -> dict[str, Any]:
    """Which annotated shots a candidate window covers (label-agnostic).

    An event is covered when a window overlaps its [release, rim crossing or
    anchor] interval widened by ``tolerance_sec`` (annotations are coarse).
    """
    rows = []
    covered_by: dict[str, list[str]] = {c["candidate_id"]: [] for c in candidates}
    for event in events:
        start = event.get("shot_release_sec")
        end = event.get("rim_crossing_sec") or event.get("anchor_sec")
        if start is None:
            start = end
        lo, hi = start - tolerance_sec, end + tolerance_sec
        hits = [
            c["candidate_id"]
            for c in candidates
            if c["start_sec"] <= hi and c["end_sec"] >= lo
        ]
        for hit in hits:
            covered_by[hit].append(event["event_id"])
        rows.append(
            {
                "event_id": event["event_id"],
                "label": event["label"],
                "interval_sec": [start, end],
                "candidates": hits,
            }
        )
    return {
        "events": rows,
        "events_covered": sum(1 for r in rows if r["candidates"]),
        "candidates_matching_an_event": sum(1 for v in covered_by.values() if v),
        "candidates_without_event": [k for k, v in covered_by.items() if not v],
        "tolerance_sec": tolerance_sec,
    }
