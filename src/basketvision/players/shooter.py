"""Shooter attribution (TASK 029).

For each shot, the ball's final ascent is found and its holder is the
shooter:

1. **Ascent:** in the ``window_sec`` before the first frame above the rim
   (``first_above_rim_sec`` of the shot classifier), the apex is the
   highest observed ball; walking back from it while the ball keeps rising
   (within ``ascent_tolerance_px``) gives the start of the ascent.
2. **Holding:** from ``hold_margin_sec`` before the ascent start to the
   first frame above the rim, each tracked player scores one per observed
   frame where the ball centre is within ``max_distance`` box heights of
   the upper ``upper_share`` of its box.
3. **Decision:** the top scorer wins when it scores at least ``min_ratio``
   times the second. Otherwise, among the close candidates, the only one
   with a shot class of the detector (``support_classes`` within
   ``support_window_sec`` before the ascent start, up to the first frame
   above the rim) wins; if none or several have one, the shooter is
   ``null`` (ambiguous).
4. Team and number come from the identity of the chosen track at its last
   holding frame (D040); when that point has no number, from the track's
   identity span nearest in time without a switch in between.

Pure functions; ``shooter_run`` does the I/O.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, ValidationError

from basketvision.config import ConfigError, StrictConfig


class ShooterConfig(StrictConfig):
    schema_version: Literal["1.0"]
    window_sec: float = Field(gt=0)
    ascent_tolerance_px: float = Field(ge=0)
    hold_margin_sec: float = Field(ge=0)
    upper_share: float = Field(gt=0, le=1)
    max_distance: float = Field(ge=0)
    min_ratio: float = Field(ge=1)
    support_window_sec: float = Field(ge=0)
    support_classes: list[str]
    max_identity_gap_sec: float = Field(ge=0)


def load_shooter_config(path: str | Path) -> ShooterConfig:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return ShooterConfig.model_validate(payload)
    except OSError as exc:
        raise ConfigError(f"Unable to read '{config_path}': {exc}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(f"Invalid shooter config '{config_path}': {exc}") from exc


def ball_distance(
    ball: list[int] | tuple[int, ...],
    box: list[int] | tuple[int, ...],
    upper_share: float,
) -> float:
    """Ball centre to the upper part of a player box, in box heights."""
    cx, cy = (ball[0] + ball[2]) / 2, (ball[1] + ball[3]) / 2
    x1, y1, x2, y2 = box
    height = max(y2 - y1, 1)
    dx = max(x1 - cx, 0.0, cx - x2)
    dy = max(y1 - cy, 0.0, cy - (y1 + upper_share * height))
    return float((dx**2 + dy**2) ** 0.5 / height)


@dataclass
class Candidate:
    track_id: int
    box: list[int]
    team_id: str | None
    number: str | None
    status: str
    class_name: str


@dataclass
class Holder:
    track_id: int
    frames: int
    last_decode_index: int
    last_sec: float
    last: Candidate
    min_distance: float
    classes: list[str] = field(default_factory=list)


@dataclass
class Decision:
    ascent_start_sec: float | None
    apex_sec: float | None
    shooter: Holder | None
    alternatives: list[Holder]
    reason: str
    frames_with_ball: int = 0


BallFrame = tuple[int, float, list[int]]  # decode index, time, ball box


def ascent_start(frames: list[BallFrame], tolerance_px: float) -> tuple[int, int]:
    """Indices of the ascent start and of the apex (highest ball)."""
    centres = [(box[1] + box[3]) / 2 for _, _, box in frames]
    apex = min(range(len(frames)), key=lambda i: centres[i])
    start = apex
    while start > 0 and centres[start - 1] >= centres[start] - tolerance_px:
        start -= 1
    return start, apex


def decide(
    frames: list[BallFrame],
    candidates: dict[int, list[Candidate]],
    classes: dict[int, list[tuple[float, str]]],
    top_sec: float,
    config: ShooterConfig,
) -> Decision:
    """``frames``: observed ball of the window in time order;
    ``candidates``: tracked players per decode index; ``classes``: per
    track, its (time, detector class) observations."""
    if not frames:
        return Decision(None, None, None, [], "no_ball_observed")
    start, apex = ascent_start(frames, config.ascent_tolerance_px)
    start_sec, apex_sec = frames[start][1], frames[apex][1]
    holders: dict[int, Holder] = {}
    for decode_index, when, box in frames:
        if when < start_sec - config.hold_margin_sec:
            continue
        for c in candidates.get(decode_index, []):
            distance = ball_distance(box, c.box, config.upper_share)
            if distance > config.max_distance:
                continue
            h = holders.get(c.track_id)
            if h is None:
                holders[c.track_id] = Holder(
                    c.track_id, 1, decode_index, when, c, distance
                )
            else:
                h.frames += 1
                h.last_decode_index, h.last_sec, h.last = decode_index, when, c
                h.min_distance = min(h.min_distance, distance)
    for h in holders.values():
        h.classes = sorted(
            {
                name
                for when, name in classes.get(h.track_id, [])
                if name in config.support_classes
                and start_sec - config.support_window_sec <= when <= top_sec
            }
        )
    ranked = sorted(holders.values(), key=lambda h: (-h.frames, h.min_distance))
    if not ranked:
        return Decision(
            start_sec, apex_sec, None, [], "no_player_holds_the_ball", len(frames)
        )
    best = ranked[0]
    close = [h for h in ranked if h.frames * config.min_ratio > best.frames]
    if len(close) == 1:
        return Decision(
            start_sec, apex_sec, best, ranked[1:], "most_holding_frames", len(frames)
        )
    backed = [h for h in close if h.classes]
    if len(backed) == 1:
        others = [h for h in ranked if h is not backed[0]]
        return Decision(
            start_sec, apex_sec, backed[0], others, "shot_class_tie_break",
            len(frames),
        )  # fmt: skip
    return Decision(start_sec, apex_sec, None, ranked, "ambiguous", len(frames))


def track_identity(
    track: dict[str, Any], time: float, max_gap_sec: float
) -> tuple[str | None, str | None, float | None]:
    """Team, number and time distance of the track's identity at ``time``:
    the span containing it, else the nearest span within ``max_gap_sec``
    that the track still followed at ``time`` (the previous span unless it
    was closed by then; the next one unless a switch happened in between)."""
    spans = track["spans"]
    for span in spans:
        if span["start_sec"] <= time <= span["end_sec"]:
            return span["team_id"], span["number"], 0.0
    previous = next((s for s in reversed(spans) if s["end_sec"] < time), None)
    following = next((s for s in spans if s["start_sec"] > time), None)
    options = []
    if previous is not None and (
        previous["end_reason"] == "open"
        or (
            previous["end_reason"] == "taken"
            and previous.get("closed_sec") is not None
            and time < previous["closed_sec"]
        )
    ):
        options.append((time - previous["end_sec"], previous))
    if following is not None and (
        previous is None or previous["end_reason"] != "switch"
    ):
        options.append((following["start_sec"] - time, following))
    options = [o for o in options if o[0] <= max_gap_sec]
    if not options:
        return None, None, None
    gap, span = min(options, key=lambda o: o[0])
    return span["team_id"], span["number"], round(gap, 3)
