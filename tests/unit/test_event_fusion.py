from __future__ import annotations

import pytest
from pydantic import ValidationError

from basketvision.annotation.schema import SourceVideo
from basketvision.events.fusion import (
    DEFAULT_EVENT_FUSION_CONFIG,
    Draft,
    EventFusionConfig,
    anchor_for,
    fuse,
    load_event_fusion_config,
    review_reason,
)
from basketvision.events.schema import (
    AnchorType,
    Clip,
    Event,
    EventsManifest,
    EventStatus,
    Evidence,
    FrameRef,
    Provenance,
    RunInfo,
    RunInput,
)

# Explicit values so the tests do not depend on the tunable repository config.
CONFIG = EventFusionConfig(
    schema_version="1.0",
    clip_pre_sec=8.0,
    clip_post_sec=4.0,
    dedupe_window_sec=2.0,
    evidence_half_window_sec=1.0,
)
SHA = "a" * 64
PROVENANCE = (Provenance(stage="shot_rules", file="shots.json", sha256=SHA),)


def _draft(
    candidate_id: str,
    anchor: float,
    status: str = "made",
    *,
    score: float | None = 0.8,
    side: str | None = "right",
    segment: tuple[float, float] = (0.0, 100.0),
    segment_id: str = "segment_01",
) -> Draft:
    status_enum = EventStatus(status)
    made = status_enum is EventStatus.MADE
    return Draft(
        status=status_enum,
        segment_id=segment_id,
        segment_start_sec=segment[0],
        segment_end_sec=segment[1],
        candidate_id=candidate_id,
        hoop_side=side,
        rim_crossing_sec=anchor if made else None,
        anchor_sec=anchor,
        anchor_type=AnchorType.OBSERVED_RIM_CROSSING
        if made
        else AnchorType.CLOSEST_OBSERVED_RIM_APPROACH,
        event_score=None if status_enum is EventStatus.UNCERTAIN else score,
        reasons=("above_rim",),
        review_reason="lost" if status_enum is EventStatus.UNCERTAIN else None,
        provenance=PROVENANCE,
    )


def _event(**overrides) -> Event:
    values = {
        "id": "ev_0001",
        "status": "made",
        "segment_id": "segment_01",
        "candidate_id": "cand_0001",
        "rim_crossing_sec": 19.5,
        "anchor_sec": 19.5,
        "anchor_type": "observed_rim_crossing",
        "event_score": 0.9,
        "reasons": ["crossed_through_rim"],
        "evidence": [],
        "provenance": [{"stage": "shot_rules"}],
        "clip": {"start_sec": 11.5, "end_sec": 23.5},
    }
    values.update(overrides)
    return Event.model_validate(values)


# --- schema ------------------------------------------------------------------


def test_valid_event_has_null_team_player_points_and_uncalibrated_score() -> None:
    event = _event()
    assert (event.team_id, event.player_id, event.points) == (None, None, None)
    assert event.score_is_calibrated_probability is False
    with pytest.raises(ValidationError):
        _event(points=2)
    with pytest.raises(ValidationError):
        _event(score_is_calibrated_probability=True)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"status": "uncertain", "event_score": None}, "review_reason"),
        ({"status": "uncertain", "review_reason": "  "}, "review_reason"),
        ({"review_reason": "why"}, "only uncertain"),
        ({"rim_crossing_sec": None}, "observed_rim_crossing anchor"),
        ({"rim_crossing_sec": 19.0}, "observed_rim_crossing anchor"),
        (
            {"status": "missed", "anchor_type": "closest_observed_rim_approach"},
            "no rim crossing",
        ),
        ({"shot_release_sec": 20.0}, "cannot follow"),
        ({"clip": {"start_sec": 20.0, "end_sec": 30.0}}, "contain anchor"),
        ({"id": "event_1"}, "pattern"),
    ],
)
def test_schema_rejects_inconsistent_events(overrides: dict, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _event(**overrides)


def test_missing_timestamps_stay_null_with_a_declared_anchor() -> None:
    event = _event(
        status="missed",
        rim_crossing_sec=None,
        anchor_type="closest_observed_rim_approach",
    )
    assert event.shot_release_sec is None and event.rim_crossing_sec is None
    assert event.anchor_type is AnchorType.CLOSEST_OBSERVED_RIM_APPROACH


def test_evidence_boxes_must_match_frames_and_interval() -> None:
    ref = FrameRef(decode_index=3, source_time_sec=10.0)
    with pytest.raises(ValidationError, match="same length"):
        Evidence(
            kind="ball_rim_trajectory", start_sec=9, end_sec=11, frame_refs=[ref],
            ball_boxes_xyxy=[], rim_boxes_xyxy=[None],
            ball_tracks_file="b.json", ball_tracks_sha256=SHA,
        )  # fmt: skip
    with pytest.raises(ValidationError, match="outside"):
        Evidence(
            kind="ball_rim_trajectory", start_sec=11, end_sec=12, frame_refs=[ref],
            ball_boxes_xyxy=[(1, 2, 3, 4)], rim_boxes_xyxy=[None],
            ball_tracks_file="b.json", ball_tracks_sha256=SHA,
        )  # fmt: skip


def test_manifest_requires_order_unique_ids_and_times_inside_the_video() -> None:
    def manifest(*events: Event, duration: float = 100.0) -> EventsManifest:
        return EventsManifest(
            source_video=SourceVideo(id="v", path="v.mp4", duration_sec=duration),
            run=RunInfo(
                id="r",
                created_at_utc="now",
                config_snapshot="c.yaml",
                inputs=[RunInput(path="s.json", sha256=SHA)],
            ),
            events=list(events),
        )

    first, second = _event(), _event(
        id="ev_0002", anchor_sec=40.0, rim_crossing_sec=40.0,
        clip={"start_sec": 32.0, "end_sec": 44.0},
    )  # fmt: skip
    assert len(manifest(first, second).events) == 2
    with pytest.raises(ValidationError, match="ordered"):
        manifest(second, first)
    with pytest.raises(ValidationError, match="unique"):
        manifest(first, first)
    with pytest.raises(ValidationError, match="past the source"):
        manifest(first, second, duration=42.0)


# --- fusion ------------------------------------------------------------------


def test_events_are_ordered_numbered_and_clipped_to_the_video() -> None:
    drafts = [_draft("c2", 50.0, "missed"), _draft("c1", 3.0), _draft("c3", 98.0)]
    events, discarded = fuse(drafts, CONFIG, duration_sec=100.0)

    assert [e.id for e in events] == ["ev_0001", "ev_0002", "ev_0003"]
    assert [e.candidate_id for e in events] == ["c1", "c2", "c3"]
    assert (events[0].clip.start_sec, events[0].clip.end_sec) == (0.0, 7.0)
    assert (events[2].clip.start_sec, events[2].clip.end_sec) == (90.0, 100.0)
    assert discarded == []
    assert all(e.shot_release_sec is None for e in events)


def test_double_event_from_overlapping_segments_is_merged() -> None:
    drafts = [
        _draft("s1/c1", 30.0, score=0.7, segment_id="segment_01"),
        _draft("s2/c1", 30.4, score=0.9, segment_id="segment_02"),
    ]
    (event,) = fuse(drafts, CONFIG, duration_sec=100.0)[0]

    assert event.candidate_id == "s2/c1"  # higher score kept
    assert event.merged_candidate_ids == ["s1/c1"]
    assert event.status is EventStatus.MADE


def test_decided_duplicate_beats_uncertain_one() -> None:
    drafts = [_draft("a", 30.0, "uncertain"), _draft("b", 31.0, "missed", score=0.4)]
    (event,) = fuse(drafts, CONFIG, duration_sec=100.0)[0]
    assert event.status is EventStatus.MISSED and event.merged_candidate_ids == ["a"]


def test_conflicting_duplicates_become_uncertain_with_a_reason() -> None:
    drafts = [_draft("a", 30.0, "made"), _draft("b", 30.5, "missed", score=0.6)]
    (event,) = fuse(drafts, CONFIG, duration_sec=100.0)[0]

    assert event.status is EventStatus.UNCERTAIN
    assert event.event_score is None
    assert "disagree" in event.review_reason and "made (a)" in event.review_reason
    assert "conflicting_duplicates" in event.reasons


def test_close_events_at_different_hoops_or_far_apart_are_kept() -> None:
    drafts = [
        _draft("a", 30.0, side="right"),
        _draft("b", 30.5, side="left"),
        _draft("c", 33.0, side="right"),  # beyond the 2 s window
    ]
    events, _ = fuse(drafts, CONFIG, duration_sec=100.0)
    assert [e.candidate_id for e in events] == ["a", "b", "c"]


def test_anchor_outside_its_segment_is_discarded() -> None:
    drafts = [_draft("a", 5.0, segment=(10.0, 70.0)), _draft("b", 20.0)]
    events, discarded = fuse(drafts, CONFIG, duration_sec=100.0)
    assert [e.candidate_id for e in events] == ["b"]
    assert discarded[0]["reason"] == "anchor_outside_segment"


def test_vfr_timestamps_are_copied_not_recomputed() -> None:
    # Irregular PTS-derived times must survive unchanged (no frame/fps rounding).
    times = [12.345678, 40.000001, 61.98765]
    drafts = [_draft(f"c{i}", t) for i, t in enumerate(times)]
    events, _ = fuse(drafts, CONFIG, duration_sec=100.0)
    assert [e.anchor_sec for e in events] == times
    assert [e.rim_crossing_sec for e in events] == times


# --- anchors and review reasons ---------------------------------------------


def test_anchor_prefers_observed_crossing_then_observed_approach() -> None:
    candidate = {"candidate_id": "c", "closest_approach_sec": 9.0}
    made = {"reasons": ["crossed_through_rim"], "rim_height_crossing_sec": 10.0}
    assert anchor_for(made, candidate) == (10.0, AnchorType.OBSERVED_RIM_CROSSING, 10.0)

    missed = {
        "reasons": ["crossed_outside_rim"],
        "rim_height_crossing_sec": 12.0,  # outside the rim: not a rim crossing
        "closest_observed_sec": 11.0,
    }
    assert anchor_for(missed, candidate) == (
        11.0,
        AnchorType.CLOSEST_OBSERVED_RIM_APPROACH,
        None,
    )
    unseen = {"reasons": ["lost_at_rim"], "closest_observed_sec": None}
    assert anchor_for(unseen, candidate)[1] is AnchorType.CANDIDATE_CLOSEST_APPROACH


def test_review_reason_is_readable() -> None:
    assert "not observed again" in review_reason(["above_rim", "lost_at_rim"])
    assert review_reason(["weird"]).startswith("the rules could not decide")


def test_clip_must_have_positive_length() -> None:
    with pytest.raises(ValidationError):
        Clip(start_sec=5.0, end_sec=5.0)


def test_repository_config_is_valid() -> None:
    config = load_event_fusion_config(DEFAULT_EVENT_FUSION_CONFIG)
    assert (config.clip_pre_sec, config.clip_post_sec) == (5.0, 2.0)  # D024


def test_evidence_interval_is_rounded_before_frames_are_selected() -> None:
    from basketvision.events.fusion_run import evidence_interval

    lo, hi = evidence_interval(10.0, 20.0, 13.3456789, 1.0)
    assert (lo, hi) == (12.346, 14.346)
    # A frame just above the unrounded lower bound lies outside the stored one;
    # selecting against the returned bounds keeps it out of the evidence.
    frame_sec = 12.345700
    assert frame_sec > 13.3456789 - 1.0 and not lo <= frame_sec <= hi
    assert evidence_interval(10.0, 20.0, 10.5, 1.0) == (10.0, 11.5)
