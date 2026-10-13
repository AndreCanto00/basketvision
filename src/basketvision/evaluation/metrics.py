"""Matching and metrics of predicted events against the ground truth (TASK 016).

Pure functions. Edge cases and their handling:

* **Scope.** Only segments whose annotation review is ``completed`` are
  evaluated. Predictions outside every evaluated segment are listed but not
  counted.
* **Time.** Both sides are compared on ``anchor_sec`` (the annotation's anchor
  equals its rim crossing when one was annotated; the prediction's anchor is
  its observed rim crossing when there is one, otherwise a declared anchor).
* **1:1 matching.** Optimal assignment (Hungarian, ``scipy``) over pairs within
  ``match_tolerance_sec``: first the largest number of matches, then the
  smallest total |time error|. No prediction or annotation is used twice.
* **Made metrics.** Predicted ``made`` vs annotated ``made`` (evaluable). A
  predicted ``made`` left unmatched but within tolerance of an annotated
  ``uncertain`` or ``not_evaluable`` event is reported as *ignored*, neither
  TP nor FP, because the annotation cannot settle it. Predicted ``missed`` and
  ``uncertain`` never count as made predictions.
* **Confusion.** All annotated events vs all predicted events of the evaluated
  segments, matched 1:1 the same way; unmatched ones go to the ``none`` row or
  column.
* **Zero denominators** give ``null`` with an explanation, never 100%.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

STATUSES = ("made", "missed", "uncertain")


@dataclass(frozen=True)
class GtEvent:
    event_id: str
    segment_id: str
    label: str  # made | missed | uncertain
    time_sec: float
    evaluable: bool = True


@dataclass(frozen=True)
class PredEvent:
    event_id: str
    status: str  # made | missed | uncertain
    time_sec: float


@dataclass(frozen=True)
class SegmentInfo:
    segment_id: str
    start_sec: float
    end_sec: float
    difficulty: str
    completed: bool


def match_events(
    predicted: Sequence[PredEvent],
    annotated: Sequence[GtEvent],
    tolerance_sec: float,
) -> list[tuple[int, int]]:
    """Optimal 1:1 pairs (prediction index, annotation index) within tolerance."""
    if not predicted or not annotated:
        return []
    errors = np.array(
        [[abs(p.time_sec - g.time_sec) for g in annotated] for p in predicted]
    )
    feasible = errors <= tolerance_sec + 1e-9
    # An infeasible pair costs more than every feasible pair together, so the
    # assignment maximizes the number of matches before minimizing error.
    big = float(errors[feasible].sum()) + 1.0 if feasible.any() else 1.0
    cost = np.where(feasible, errors, big)
    rows, cols = linear_sum_assignment(cost)
    return sorted(
        (int(r), int(c)) for r, c in zip(rows, cols, strict=True) if feasible[r, c]
    )


def _ratio(numerator: int, denominator: int, why: str) -> dict[str, Any]:
    if denominator == 0:
        return {"value": None, "explanation": why}
    return {"value": round(numerator / denominator, 4), "explanation": None}


def made_metrics(
    predicted: Sequence[PredEvent],
    annotated: Sequence[GtEvent],
    tolerance_sec: float,
    minutes: float,
) -> dict[str, Any]:
    made_pred = [p for p in predicted if p.status == "made"]
    made_gt = [g for g in annotated if g.label == "made" and g.evaluable]
    pairs = match_events(made_pred, made_gt, tolerance_sec)
    matched_pred = {i for i, _ in pairs}
    matched_gt = {j for _, j in pairs}
    unsure_gt = [g for g in annotated if g.label != "made" and (
        g.label == "uncertain" or not g.evaluable
    )]  # fmt: skip
    leftover = [p for i, p in enumerate(made_pred) if i not in matched_pred]
    ignored_pairs = match_events(leftover, unsure_gt, tolerance_sec)
    ignored = {leftover[i].event_id: unsure_gt[j].event_id for i, j in ignored_pairs}
    false_pos = [p for p in leftover if p.event_id not in ignored]
    false_neg = [g for j, g in enumerate(made_gt) if j not in matched_gt]
    tp, fp, fn = len(pairs), len(false_pos), len(false_neg)
    precision = _ratio(tp, tp + fp, "no made prediction in the evaluated segments")
    recall = _ratio(tp, tp + fn, "no annotated made shot in the evaluated segments")
    f1: dict[str, Any]
    if precision["value"] is None or recall["value"] is None:
        f1 = {"value": None, "explanation": "precision or recall undefined"}
    elif precision["value"] + recall["value"] == 0:
        f1 = {"value": 0.0, "explanation": None}
    else:
        p, r = precision["value"], recall["value"]
        f1 = {"value": round(2 * p * r / (p + r), 4), "explanation": None}
    errors = [made_pred[i].time_sec - made_gt[j].time_sec for i, j in pairs]
    absolute = [abs(e) for e in errors]
    fp_per_minute = (
        {"value": round(fp / minutes, 4), "explanation": None}
        if minutes > 0
        else {"value": None, "explanation": "no evaluated time"}
    )
    return {
        "annotated_made": len(made_gt),
        "predicted_made": len(made_pred),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fp_per_minute": fp_per_minute,
        "evaluated_minutes": round(minutes, 3),
        "ignored_predictions": [
            {"pred_event_id": k, "annotation_event_id": v} for k, v in ignored.items()
        ],
        "time_error_sec": {
            "n": len(errors),
            "mean_signed": round(statistics.fmean(errors), 3) if errors else None,
            "mean_absolute": round(statistics.fmean(absolute), 3) if errors else None,
            "median_absolute": round(statistics.median(absolute), 3)
            if errors
            else None,
            "max_absolute": round(max(absolute), 3) if errors else None,
            "explanation": None
            if errors
            else "no matched made pair: time error undefined",
        },
        "matches": [
            {
                "pred_event_id": made_pred[i].event_id,
                "annotation_event_id": made_gt[j].event_id,
                "pred_sec": made_pred[i].time_sec,
                "annotation_sec": made_gt[j].time_sec,
                "error_sec": round(made_pred[i].time_sec - made_gt[j].time_sec, 3),
            }
            for i, j in pairs
        ],
        "false_positives": [
            {"pred_event_id": p.event_id, "pred_sec": p.time_sec} for p in false_pos
        ],
        "false_negatives": [
            {"annotation_event_id": g.event_id, "annotation_sec": g.time_sec}
            for g in false_neg
        ],
    }


def confusion(
    predicted: Sequence[PredEvent],
    annotated: Sequence[GtEvent],
    tolerance_sec: float,
) -> dict[str, Any]:
    """Annotated label × predicted status, ``none`` for unmatched sides."""
    pairs = match_events(predicted, annotated, tolerance_sec)
    counts: Counter[tuple[str, str]] = Counter()
    rows = []
    matched_pred = {i for i, _ in pairs}
    matched_gt = {j for _, j in pairs}
    for i, j in pairs:
        gt = annotated[j]
        label = gt.label if gt.evaluable else "not_evaluable"
        counts[(label, predicted[i].status)] += 1
        rows.append(
            {
                "annotation_event_id": gt.event_id,
                "annotation_label": label,
                "annotation_sec": gt.time_sec,
                "pred_event_id": predicted[i].event_id,
                "pred_status": predicted[i].status,
                "pred_sec": predicted[i].time_sec,
            }
        )
    for j, gt in enumerate(annotated):
        if j not in matched_gt:
            label = gt.label if gt.evaluable else "not_evaluable"
            counts[(label, "none")] += 1
            rows.append(
                {
                    "annotation_event_id": gt.event_id,
                    "annotation_label": label,
                    "annotation_sec": gt.time_sec,
                    "pred_event_id": None,
                    "pred_status": "none",
                    "pred_sec": None,
                }
            )
    for i, pred in enumerate(predicted):
        if i not in matched_pred:
            counts[("none", pred.status)] += 1
            rows.append(
                {
                    "annotation_event_id": None,
                    "annotation_label": "none",
                    "annotation_sec": None,
                    "pred_event_id": pred.event_id,
                    "pred_status": pred.status,
                    "pred_sec": pred.time_sec,
                }
            )
    labels = [*STATUSES, "not_evaluable", "none"]
    table = {
        label: {status: counts[(label, status)] for status in (*STATUSES, "none")}
        for label in labels
    }
    rows.sort(key=lambda r: r["annotation_sec"] if r["annotation_sec"] is not None
              else r["pred_sec"])  # fmt: skip
    return {"table": table, "rows": rows}


def evaluate(
    predicted: Sequence[PredEvent],
    annotated: Sequence[GtEvent],
    segments: Sequence[SegmentInfo],
    tolerance_sec: float,
) -> dict[str, Any]:
    evaluated = [s for s in segments if s.completed]

    def inside(time_sec: float, segs: Sequence[SegmentInfo]) -> bool:
        return any(s.start_sec <= time_sec <= s.end_sec for s in segs)

    def scope(segs: Sequence[SegmentInfo]):
        ids = {s.segment_id for s in segs}
        preds = [p for p in predicted if inside(p.time_sec, segs)]
        gts = [g for g in annotated if g.segment_id in ids]
        minutes = sum(s.end_sec - s.start_sec for s in segs) / 60
        return preds, gts, minutes

    preds, gts, minutes = scope(evaluated)
    per_segment = []
    for segment in evaluated:
        p, g, m = scope([segment])
        per_segment.append(
            {
                "segment_id": segment.segment_id,
                "difficulty": segment.difficulty,
                **made_metrics(p, g, tolerance_sec, m),
            }
        )
    per_difficulty = {}
    for difficulty in ("easy", "medium", "hard"):
        group = [s for s in evaluated if s.difficulty == difficulty]
        p, g, m = scope(group)
        per_difficulty[difficulty] = {
            "segments": len(group),
            **(
                made_metrics(p, g, tolerance_sec, m)
                if group
                else {"explanation": "no evaluated segment of this difficulty"}
            ),
        }
    return {
        "evaluated_segments": [s.segment_id for s in evaluated],
        "not_evaluated_segments": [s.segment_id for s in segments if not s.completed],
        "predictions_outside_evaluated_segments": [
            {"pred_event_id": p.event_id, "status": p.status, "pred_sec": p.time_sec}
            for p in predicted
            if not inside(p.time_sec, evaluated)
        ],
        "made": made_metrics(preds, gts, tolerance_sec, minutes),
        "per_segment": per_segment,
        "per_difficulty": per_difficulty,
        "confusion": confusion(preds, gts, tolerance_sec),
    }
