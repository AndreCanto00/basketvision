from __future__ import annotations

import pytest

from basketvision.evaluation.metrics import (
    GtEvent,
    PredEvent,
    SegmentInfo,
    confusion,
    evaluate,
    made_metrics,
    match_events,
)

SEG = SegmentInfo("s1", 0.0, 120.0, "easy", True)


def _gt(event_id, time, label="made", evaluable=True, segment="s1") -> GtEvent:
    return GtEvent(event_id, segment, label, time, evaluable)


def _pred(event_id, time, status="made") -> PredEvent:
    return PredEvent(event_id, status, time)


def test_assignment_maximizes_matches_where_nearest_first_would_not() -> None:
    # Nearest-first would pair A with X (0.1 s) and leave B and Y unmatched.
    preds = [_pred("A", 2.0), _pred("B", 4.5)]
    gts = [_gt("X", 2.1), _gt("Y", 0.0)]
    assert match_events(preds, gts, 3.0) == [(0, 1), (1, 0)]


def test_no_double_match_and_minimal_error_among_equal_counts() -> None:
    preds = [_pred("A", 10.0), _pred("B", 10.4)]
    gts = [_gt("X", 10.5)]
    assert match_events(preds, gts, 3.0) == [(1, 0)]  # closer one, used once


def test_tolerance_is_inclusive_and_configurable() -> None:
    assert match_events([_pred("A", 13.0)], [_gt("X", 10.0)], 3.0) == [(0, 0)]
    assert match_events([_pred("A", 13.01)], [_gt("X", 10.0)], 3.0) == []
    assert match_events([_pred("A", 13.01)], [_gt("X", 10.0)], 5.0) == [(0, 0)]


def test_made_metrics_counts_and_signed_time_error() -> None:
    preds = [_pred("p1", 19.5), _pred("p2", 60.0), _pred("p3", 80.0, "missed")]
    gts = [_gt("g1", 19.0), _gt("g2", 100.0)]
    m = made_metrics(preds, gts, 3.0, minutes=2.0)

    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1)
    assert m["precision"]["value"] == 0.5 and m["recall"]["value"] == 0.5
    assert m["f1"]["value"] == 0.5
    assert m["fp_per_minute"]["value"] == 0.5
    assert m["time_error_sec"]["mean_signed"] == pytest.approx(0.5)
    assert m["false_positives"] == [{"pred_event_id": "p2", "pred_sec": 60.0}]
    assert m["false_negatives"] == [
        {"annotation_event_id": "g2", "annotation_sec": 100.0}
    ]


def test_zero_denominators_are_null_with_explanation() -> None:
    m = made_metrics([], [], 3.0, minutes=1.0)
    assert m["precision"] == {
        "value": None,
        "explanation": "no made prediction in the evaluated segments",
    }
    assert m["recall"]["value"] is None and m["recall"]["explanation"]
    assert m["f1"]["value"] is None
    assert m["time_error_sec"]["n"] == 0 and m["time_error_sec"]["explanation"]
    # Predictions but no annotated made: precision defined (0), recall null.
    m = made_metrics([_pred("p", 5.0)], [], 3.0, minutes=1.0)
    assert m["precision"]["value"] == 0.0 and m["recall"]["value"] is None
    assert made_metrics([], [], 3.0, minutes=0.0)["fp_per_minute"]["value"] is None


def test_made_on_uncertain_or_not_evaluable_annotation_is_ignored() -> None:
    preds = [_pred("p1", 10.0), _pred("p2", 30.0), _pred("p3", 50.0)]
    gts = [
        _gt("u", 10.5, "uncertain"),
        _gt("n", 30.5, "uncertain", evaluable=False),
        _gt("m", 50.0, "missed"),
    ]
    m = made_metrics(preds, gts, 3.0, minutes=1.0)
    assert {r["pred_event_id"] for r in m["ignored_predictions"]} == {"p1", "p2"}
    assert m["fp"] == 1  # a made prediction on an annotated miss is a FP
    assert m["tp"] == 0 and m["fn"] == 0


def test_confusion_table_and_unmatched_rows() -> None:
    preds = [_pred("p1", 10.0), _pred("p2", 30.0, "uncertain"), _pred("p3", 70.0)]
    gts = [_gt("g1", 10.2), _gt("g2", 30.0, "missed"), _gt("g3", 50.0, "missed")]
    result = confusion(preds, gts, 3.0)
    table = result["table"]
    assert table["made"]["made"] == 1
    assert table["missed"]["uncertain"] == 1
    assert table["missed"]["none"] == 1
    assert table["none"]["made"] == 1
    assert [r["pred_event_id"] for r in result["rows"]] == ["p1", "p2", None, "p3"]


def test_incomplete_segments_are_not_evaluated() -> None:
    segments = [SEG, SegmentInfo("s2", 200.0, 320.0, "hard", False)]
    preds = [_pred("p1", 19.0), _pred("p2", 250.0)]
    gts = [_gt("g1", 19.0), _gt("g2", 250.0, segment="s2")]
    result = evaluate(preds, gts, segments, 3.0)

    assert result["evaluated_segments"] == ["s1"]
    assert result["not_evaluated_segments"] == ["s2"]
    assert result["predictions_outside_evaluated_segments"][0]["pred_event_id"] == "p2"
    assert (result["made"]["tp"], result["made"]["fp"], result["made"]["fn"]) == (
        1,
        0,
        0,
    )
    assert result["per_difficulty"]["hard"]["segments"] == 0
    assert "explanation" in result["per_difficulty"]["hard"]
    assert result["per_difficulty"]["easy"]["tp"] == 1
    assert result["per_segment"][0]["segment_id"] == "s1"
