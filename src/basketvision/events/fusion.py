"""Fuse classified candidates into validated events (TASK 015).

Pure functions. A *draft* is one classified candidate (TASK 014) that is not
``not_a_shot``. Fusion:

1. **Anchor** — the observed rim crossing through the rim when there is one
   (``rim_crossing_sec`` = anchor); otherwise the closest *observed* approach
   to the rim; only without any observation the candidate's closest approach
   (which may come from an interpolated position). ``anchor_type`` declares
   which. ``shot_release_sec`` stays ``null``: the release is not observed by
   any stage yet.
2. **Temporal filter** — a draft whose anchor lies outside its segment is
   discarded (``anchor_outside_segment``).
3. **De-duplication** — drafts of the same hoop side with anchors within
   ``dedupe_window_sec`` are one shot (e.g. overlapping segments). The kept
   draft is a decided one (made/missed) over an uncertain one, then the higher
   score, then the earlier anchor; the others are listed in
   ``merged_candidate_ids``. If decided duplicates disagree (made vs missed),
   the event becomes ``uncertain`` with that review reason.
4. **Ordering and IDs** — by anchor time, ``ev_0001``…; clip
   ``[anchor − clip_pre_sec, anchor + clip_post_sec]`` clipped to the video.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, ValidationError

from basketvision.config import ConfigError, StrictConfig
from basketvision.events.schema import (
    AnchorType,
    Clip,
    Event,
    EventStatus,
    Evidence,
    Provenance,
)

DEFAULT_EVENT_FUSION_CONFIG = Path("configs/event_fusion.yaml")

REVIEW_REASONS = {
    "lost_at_rim": "the ball reached the rim area and was not observed again",
    "exit_unseen": "the ball crossed the rim height inside the rim but its fall "
    "through the net was not observed",
    "exit_outside_net": "the ball crossed the rim height inside the rim but was "
    "then seen away from the net",
    "no_rim_zone_entry": "the ball was seen above the rim but never in the rim "
    "zone (airball, pass or detection gap)",
}


class EventFusionConfig(StrictConfig):
    schema_version: Literal["1.0"]
    clip_pre_sec: float = Field(ge=0)
    clip_post_sec: float = Field(ge=0)
    dedupe_window_sec: float = Field(ge=0)
    evidence_half_window_sec: float = Field(gt=0)


def load_event_fusion_config(path: str | Path) -> EventFusionConfig:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return EventFusionConfig.model_validate(payload)
    except OSError as exc:
        raise ConfigError(f"Unable to read '{config_path}': {exc}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(
            f"Invalid event fusion config '{config_path}': {exc}"
        ) from exc


@dataclass(frozen=True)
class Draft:
    status: EventStatus
    segment_id: str
    segment_start_sec: float
    segment_end_sec: float
    candidate_id: str
    hoop_side: str | None
    rim_crossing_sec: float | None
    anchor_sec: float
    anchor_type: AnchorType
    event_score: float | None
    reasons: tuple[str, ...]
    review_reason: str | None
    evidence: tuple[Evidence, ...] = ()
    provenance: tuple[Provenance, ...] = ()
    merged_candidate_ids: tuple[str, ...] = field(default_factory=tuple)


def anchor_for(
    shot: dict[str, Any], candidate: dict[str, Any]
) -> tuple[float, AnchorType, float | None]:
    """(anchor_sec, anchor_type, rim_crossing_sec) without inventing a time."""
    through_rim = "crossed_through_rim" in shot["reasons"]
    if through_rim and shot.get("rim_height_crossing_sec") is not None:
        crossing = float(shot["rim_height_crossing_sec"])
        return crossing, AnchorType.OBSERVED_RIM_CROSSING, crossing
    if shot.get("closest_observed_sec") is not None:
        return (
            float(shot["closest_observed_sec"]),
            AnchorType.CLOSEST_OBSERVED_RIM_APPROACH,
            None,
        )
    if candidate.get("closest_approach_sec") is not None:
        return (
            float(candidate["closest_approach_sec"]),
            AnchorType.CANDIDATE_CLOSEST_APPROACH,
            None,
        )
    raise ValueError(f"candidate '{candidate['candidate_id']}' has no rim approach")


def review_reason(reasons: Sequence[str]) -> str:
    texts = [REVIEW_REASONS[r] for r in reasons if r in REVIEW_REASONS]
    return "; ".join(texts) or "the rules could not decide: " + ", ".join(reasons)


def _priority(draft: Draft) -> tuple[bool, float, float]:
    decided = draft.status is not EventStatus.UNCERTAIN
    return (decided, draft.event_score or 0.0, -draft.anchor_sec)


def _merge(group: list[Draft]) -> Draft:
    best = max(group, key=_priority)
    others = tuple(d.candidate_id for d in group if d is not best)
    merged = replace(best, merged_candidate_ids=best.merged_candidate_ids + others)
    decided = {d.status for d in group if d.status is not EventStatus.UNCERTAIN}
    if len(decided) > 1:
        labels = ", ".join(f"{d.status.value} ({d.candidate_id})" for d in group)
        merged = replace(
            merged,
            status=EventStatus.UNCERTAIN,
            event_score=None,
            reasons=(*merged.reasons, "conflicting_duplicates"),
            review_reason=f"duplicate detections of one shot disagree: {labels}",
        )
    return merged


def fuse(
    drafts: Sequence[Draft], config: EventFusionConfig, *, duration_sec: float
) -> tuple[list[Event], list[dict[str, Any]]]:
    """Validated, ordered, de-duplicated events and the discarded drafts."""
    discarded: list[dict[str, Any]] = []
    kept: list[Draft] = []
    for draft in drafts:
        if not draft.segment_start_sec <= draft.anchor_sec <= draft.segment_end_sec:
            discarded.append(
                {
                    "candidate_id": draft.candidate_id,
                    "segment_id": draft.segment_id,
                    "anchor_sec": draft.anchor_sec,
                    "reason": "anchor_outside_segment",
                }
            )
        else:
            kept.append(draft)
    kept.sort(key=lambda d: (d.anchor_sec, d.candidate_id))

    groups: list[list[Draft]] = []
    for draft in kept:
        group = next(
            (
                g
                for g in groups
                if (
                    g[0].hoop_side == draft.hoop_side
                    or None in (g[0].hoop_side, draft.hoop_side)
                )
                and draft.anchor_sec - g[0].anchor_sec <= config.dedupe_window_sec
            ),
            None,
        )
        if group is None:
            groups.append([draft])
        else:
            group.append(draft)
    merged = sorted((_merge(g) for g in groups), key=lambda d: d.anchor_sec)

    events = []
    for number, draft in enumerate(merged, start=1):
        clip = Clip(
            start_sec=round(max(0.0, draft.anchor_sec - config.clip_pre_sec), 3),
            end_sec=round(
                min(duration_sec, draft.anchor_sec + config.clip_post_sec), 3
            ),
        )
        events.append(
            Event(
                id=f"ev_{number:04d}",
                status=draft.status,
                segment_id=draft.segment_id,
                candidate_id=draft.candidate_id,
                merged_candidate_ids=list(draft.merged_candidate_ids),
                shot_release_sec=None,
                rim_crossing_sec=draft.rim_crossing_sec,
                anchor_sec=draft.anchor_sec,
                anchor_type=draft.anchor_type,
                event_score=draft.event_score,
                reasons=list(draft.reasons),
                evidence=list(draft.evidence),
                provenance=list(draft.provenance),
                clip=clip,
                review_reason=draft.review_reason,
            )
        )
    return events, discarded
