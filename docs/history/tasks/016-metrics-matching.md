# TASK 016 — Metrics and matching

## Authorization and scope

Approved by the user on 2026-10-13 ("sì procedi") together with the approval
of TASK 015. 1:1 matching of predicted and annotated events with a
configurable tolerance (default 3 s), TP/FP/FN, precision/recall/F1, time
error, confusion summary on complete segments, breakdown by difficulty and
segment, FP/minute, null for zero denominators. No pass/fail threshold: this
is the first baseline.

## Implementation (D022)

- `configs/evaluation.yaml`: `match_tolerance_sec: 3.0`.
- `evaluation/metrics.py` (pure):
  - scope: only segments whose annotation review is completed; predictions
    outside them are listed, not counted;
  - time reference: `anchor_sec` on both sides (the annotation's anchor is
    its rim crossing when annotated);
  - matching: optimal 1:1 assignment (`scipy.optimize.linear_sum_assignment`)
    over pairs within tolerance; infeasible pairs cost more than all feasible
    ones together, so it maximizes the number of matches first, then
    minimizes total |error|; nothing is matched twice (a test shows a case
    where nearest-first pairing loses a match);
  - made metrics: predicted `made` vs annotated evaluable `made`; a predicted
    `made` within tolerance of an annotated `uncertain` / `not_evaluable`
    event is *ignored* (neither TP nor FP); predicted `missed`/`uncertain`
    are never made predictions;
  - per difficulty (easy/medium/hard, with explanation when absent) and per
    segment; FP per evaluated minute; signed and absolute time error;
  - confusion: annotated label × predicted status with `none` for unmatched,
    plus the row list with timestamps;
  - zero denominators: `{"value": null, "explanation": …}`.
- `evaluation/run.py`, `basketvision evaluate --pred events.json --gt
  ground_truth.json --out evaluation.json`: validates both inputs, refuses
  different videos and overwrites, writes `evaluation.json` and
  `evaluation.md` (sample-size warning, tables, error list with timestamps,
  matching strategy).
- New declared dependency: SciPy 1.17.1 (BSD-3-Clause), already installed
  through rfdetr.

## Verification — 2026-10-13

- `ruff check`: PASS. `pytest`: 215 passed (8 metric unit tests: optimal vs
  nearest-first assignment, no double match with minimal error, inclusive
  configurable tolerance, counts and signed error, zero denominators, made on
  uncertain/not-evaluable annotations ignored, confusion table and rows,
  incomplete segments; 2 CLI tests).
- Baseline on `segment_01` (`artifacts/runs/task_016_evaluation/`):

| Scope | Annotated made | TP | FP | FN | Precision | Recall | F1 | FP/min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all (segment_01, easy, 60 s) | 1 | 1 | 0 | 0 | 1.000 | 1.000 | 1.000 | 0.000 |
| medium / hard | – | – | – | – | null | null | null | null (no segment) |

  - Time error: ev_0001 19.520 s vs event_0001 19.0 s → +0.52 s (annotations
    are at whole seconds).
  - Confusion: made→made 1, missed→missed 1 (44.15 vs 44.0 s), no unmatched
    predictions or annotations.
- **Interpretation:** one annotated made shot and one missed shot. These
  numbers show the pipeline works end to end on the pilot; they are not an
  estimate of precision or recall, and the TASK 014 thresholds were set on
  these same shots.

## Known limitations

- Tiny sample; only the `easy` class exists (single pilot segment).
- Annotation resolution (whole seconds) dominates the time error.
- `shot_release_sec` cannot be evaluated: no stage predicts it.

## Status

COMPLETED — baseline reviewed and approved by the user on 2026-10-13.
