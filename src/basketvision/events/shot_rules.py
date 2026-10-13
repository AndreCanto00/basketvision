"""Explicit made / missed / uncertain / not_a_shot rules (TASK 014).

Pure functions over the observed ball positions of one candidate window,
expressed relative to the rim point in rim widths (TASK 013: ``dx`` right,
``dy`` down). Interpolated positions are never evidence. Rules, in order:

1. ``not_a_shot`` — the ball is never observed above the rim
   (``never_above_rim``).
2. ``uncertain`` — the ball is never observed inside the rim zone
   (``no_rim_zone_entry``).
3. If a downward crossing of the rim height is observed (two consecutive
   observations straddling ``dy = 0``, close in time, near the rim
   horizontally), the **last** one decides:

   * through the rim (``|dx| <= rim_half_width``) and the ball then seen
     dropping below the rim while staying over the net → ``made``
     (``crossed_through_rim``, ``exit_through_net``);
   * through the rim but the exit unseen or off the net → ``uncertain``
     (``exit_unseen`` / ``exit_outside_net``);
   * outside the rim → ``missed`` (``crossed_outside_rim``).

4. Without a crossing: a bounce up off the rim followed by the ball seen
   leaving the zone → ``missed`` (``bounced_out``); otherwise ``uncertain``
   (``lost_at_rim``).

Extra reason codes (``bounced_up``, ``exit_outside_net``…) are attached when
observed. The score is a declared heuristic in [0, 1], **not a probability**:
the mean of observation coverage around the key moment, the margin of the
deciding measurement from its threshold, and the agreement of secondary
signals (1, or 0.5 when one contradicts the decision).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, ValidationError

from basketvision.config import ConfigError, StrictConfig

DEFAULT_SHOT_RULES_CONFIG = Path("configs/shot_rules.yaml")


class ShotRulesConfig(StrictConfig):
    schema_version: Literal["1.0"]
    above_min_widths: float = Field(ge=0)
    above_max_dx_widths: float = Field(gt=0)
    zone_dx_widths: float = Field(gt=0)
    zone_dy_widths: float = Field(gt=0)
    rim_half_width_widths: float = Field(gt=0)
    crossing_max_gap_sec: float = Field(gt=0)
    exit_window_sec: float = Field(gt=0)
    exit_min_drop_widths: float = Field(gt=0)
    exit_max_dx_widths: float = Field(gt=0)
    bounce_window_sec: float = Field(gt=0)
    bounce_min_rise_widths: float = Field(gt=0)
    bounce_max_dx_widths: float = Field(gt=0)
    coverage_window_sec: float = Field(gt=0)
    clip_width_px: int = Field(gt=0)


def load_shot_rules_config(path: str | Path) -> ShotRulesConfig:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return ShotRulesConfig.model_validate(payload)
    except OSError as exc:
        raise ConfigError(f"Unable to read '{config_path}': {exc}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(f"Invalid shot rules config '{config_path}': {exc}") from exc


class Decision(StrEnum):
    MADE = "made"
    MISSED = "missed"
    UNCERTAIN = "uncertain"
    NOT_A_SHOT = "not_a_shot"


@dataclass(frozen=True)
class Sample:
    """One frame of a candidate window."""

    time_sec: float
    status: str  # ball status: observed | interpolated | missing
    offset: tuple[float, float] | None  # (dx, dy) in rim widths


def _observed(samples: Sequence[Sample]) -> list[tuple[float, float, float]]:
    return [
        (s.time_sec, s.offset[0], s.offset[1])
        for s in samples
        if s.status == "observed" and s.offset is not None
    ]


def _in_zone(dx: float, dy: float, config: ShotRulesConfig) -> bool:
    return abs(dx) <= config.zone_dx_widths and abs(dy) <= config.zone_dy_widths


def _coverage(samples: Sequence[Sample], centre: float, half: float) -> float:
    """Fraction of frames within ``centre ± half`` with an observed ball."""
    inside = [s for s in samples if abs(s.time_sec - centre) <= half]
    if not inside:
        return 0.0
    return sum(1 for s in inside if s.status == "observed") / len(inside)


def _bounce(
    observed: list[tuple[float, float, float]],
    entry_sec: float,
    config: ShotRulesConfig,
) -> tuple[float, float | None]:
    """Largest upward move after the zone entry (rise, time of the top)."""
    best, top_time = 0.0, None
    lowest: float | None = None  # largest dy (lowest point) seen so far
    for t, dx, dy in observed:
        if t < entry_sec or t > entry_sec + config.bounce_window_sec:
            continue
        # Only at rim height: below the net the ball may bounce off the floor.
        if abs(dx) > config.bounce_max_dx_widths or dy > config.zone_dy_widths:
            continue
        lowest = dy if lowest is None else max(lowest, dy)
        if lowest - dy > best:
            best, top_time = lowest - dy, t
    return best, top_time


def _crossings(
    observed: list[tuple[float, float, float]],
    entry_sec: float,
    config: ShotRulesConfig,
) -> list[dict[str, float]]:
    """Downward crossings of the rim height after the zone entry."""
    found = []
    for (t0, x0, y0), (t1, x1, y1) in pairwise(observed):
        if t0 < entry_sec or t1 - t0 > config.crossing_max_gap_sec:
            continue
        if not (y0 < 0 <= y1):
            continue
        a = -y0 / (y1 - y0)
        dx = x0 + a * (x1 - x0)
        if abs(dx) > config.zone_dx_widths:
            continue
        found.append({"time_sec": t0 + a * (t1 - t0), "dx_widths": dx})
    return found


def _exit(
    observed: list[tuple[float, float, float]],
    crossing_sec: float,
    config: ShotRulesConfig,
) -> tuple[str, float | None, float]:
    """``through_net`` / ``outside_net`` / ``unseen``, its time, max |dx|."""
    max_dx = 0.0
    for t, dx, dy in observed:
        if t <= crossing_sec:
            continue
        if t > crossing_sec + config.exit_window_sec:
            break
        max_dx = max(max_dx, abs(dx))
        if dy >= config.exit_min_drop_widths:
            kind = (
                "through_net" if max_dx <= config.exit_max_dx_widths else "outside_net"
            )
            return kind, t, max_dx
    return "unseen", None, max_dx


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def classify(samples: Sequence[Sample], config: ShotRulesConfig) -> dict[str, Any]:
    """Decision, reason codes, key times and declared heuristic score."""
    observed = _observed(samples)
    above = [
        o
        for o in observed
        if o[2] <= -config.above_min_widths and abs(o[1]) <= config.above_max_dx_widths
    ]
    closest = min(observed, key=lambda o: o[1] ** 2 + o[2] ** 2, default=None)
    result: dict[str, Any] = {
        "decision": None,
        "reasons": [],
        "score": None,
        "score_components": None,
        "observed_frames": len(observed),
        "first_above_rim_sec": above[0][0] if above else None,
        # Highest observed ball near the rim horizontally (most negative dy).
        "highest_dy_widths": min(
            (
                round(o[2], 3)
                for o in observed
                if abs(o[1]) <= config.above_max_dx_widths
            ),
            default=None,
        ),
        "closest_observed_sec": None if closest is None else closest[0],
        "closest_observed_distance_widths": None
        if closest is None
        else round((closest[1] ** 2 + closest[2] ** 2) ** 0.5, 3),
        "zone_entry_sec": None,
        "rim_height_crossing_sec": None,
        "crossing_dx_widths": None,
        "exit_below_sec": None,
        "exit_max_dx_widths": None,
        "bounce_rise_widths": None,
        "bounce_top_sec": None,
    }
    if not above:
        result |= {
            "decision": Decision.NOT_A_SHOT.value,
            "reasons": ["never_above_rim"],
        }
        return result

    entry = next((o for o in observed if _in_zone(o[1], o[2], config)), None)
    if entry is None:
        result |= {
            "decision": Decision.UNCERTAIN.value,
            "reasons": ["above_rim", "no_rim_zone_entry"],
        }
        return result
    entry_sec = entry[0]
    rise, top = _bounce(observed, entry_sec, config)
    bounced = rise >= config.bounce_min_rise_widths
    crossings = _crossings(observed, entry_sec, config)
    reasons = ["above_rim", "entered_rim_zone"]
    if bounced:
        reasons.append("bounced_up")
    result |= {
        "zone_entry_sec": entry_sec,
        "bounce_rise_widths": round(rise, 3),
        "bounce_top_sec": top,
    }

    key_time = entry_sec
    margin = 0.0
    agreement = 1.0
    if crossings:
        last = crossings[-1]
        key_time = last["time_sec"]
        dx = last["dx_widths"]
        exit_kind, exit_sec, exit_dx = _exit(observed, key_time, config)
        result |= {
            "rim_height_crossing_sec": round(key_time, 3),
            "crossing_dx_widths": round(dx, 3),
            "exit_below_sec": exit_sec,
            "exit_max_dx_widths": round(exit_dx, 3),
        }
        half = config.rim_half_width_widths
        if abs(dx) <= half:
            reasons.append("crossed_through_rim")
            if exit_kind == "through_net":
                decision = Decision.MADE
                reasons.append("exit_through_net")
                margin = _clip01(1 - abs(dx) / half)
                if bounced:
                    agreement = 0.5  # a bounce before going in is possible
            else:
                decision = Decision.UNCERTAIN
                reasons.append(f"exit_{exit_kind}")
        else:
            decision = Decision.MISSED
            reasons.append("crossed_outside_rim")
            margin = _clip01((abs(dx) - half) / half)
            if exit_kind == "through_net":
                agreement = 0.5
                reasons.append("exit_through_net")
            elif exit_kind == "outside_net":
                reasons.append("exit_outside_net")
    else:
        later = [o for o in observed if top is not None and o[0] > top]
        left_zone = any(not _in_zone(o[1], o[2], config) for o in later)
        if bounced and left_zone:
            decision = Decision.MISSED
            reasons.append("bounced_out")
            key_time = top  # type: ignore[assignment]
            margin = _clip01(
                (rise - config.bounce_min_rise_widths) / config.bounce_min_rise_widths
            )
        else:
            decision = Decision.UNCERTAIN
            reasons.append("lost_at_rim")

    if decision in (Decision.MADE, Decision.MISSED):
        coverage = _coverage(samples, key_time, config.coverage_window_sec)
        components = {
            "coverage": round(coverage, 3),
            "margin": round(margin, 3),
            "agreement": agreement,
        }
        result["score"] = round(sum(components.values()) / 3, 3)
        result["score_components"] = components
    result |= {"decision": decision.value, "reasons": reasons}
    return result
