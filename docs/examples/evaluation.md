# Evaluation

Generated 2026-12-26T18:03:56+00:00. Predictions `artifacts/runs/demo_run/09_events/events.json`, ground truth `data/annotations/ground_truth.json`, tolerance 3 s. Baseline: no pass/fail threshold.

**Sample size: 4 annotated made shot(s) in 1 evaluated segment(s).** With so few events every ratio below is an anecdote, not an estimate.

## Made shots

| Scope | Annotated made | TP | FP | FN | Precision | Recall | F1 | FP/min | Time |
|---|---:|---:|---:|---:|---|---|---|---|---:|
| all evaluated | 4 | 4 | 0 | 0 | 1.000 | 1.000 | 1.000 | 0.000 | 2.92 min |
| easy (1 seg.) | 4 | 4 | 0 | 0 | 1.000 | 1.000 | 1.000 | 0.000 | 2.92 min |
| medium (0 seg.) | – | – | – | – | – | – | – | – | no evaluated segment of this difficulty |
| hard (0 seg.) | – | – | – | – | – | – | – | – | no evaluated segment of this difficulty |
| segment_01 (easy) | 4 | 4 | 0 | 0 | 1.000 | 1.000 | 1.000 | 0.000 | 2.92 min |

Time error on matched made shots (prediction − annotation): n=4, mean signed 0.309, mean |e| 0.309, median |e| 0.358, max |e| 0.495 s. Annotations are at whole seconds, so sub-second errors are within annotation resolution.

## Errors and matches (timestamps in source seconds)

| Kind | Prediction | Annotation | Pred (s) | Annotation (s) | Error (s) |
|---|---|---|---:|---:|---:|
| TP | ev_0001 | event_0001 | 19.495 | 19.000 | +0.495 |
| TP | ev_0005 | event_0005 | 88.343 | 88.000 | +0.343 |
| TP | ev_0008 | event_0008 | 144.374 | 144.000 | +0.374 |
| TP | ev_0009 | event_0009 | 163.023 | 163.000 | +0.023 |

## Confusion summary (all statuses, complete segments only)

| Annotated ↓ / Predicted → | made | missed | uncertain | none |
|---|---:|---:|---:|---:|
| made | 4 | 0 | 0 | 0 |
| missed | 0 | 3 | 2 | 0 |
| uncertain | 0 | 0 | 0 | 0 |
| not_evaluable | 0 | 0 | 0 | 0 |
| none | 0 | 0 | 0 | 0 |

| Annotation | Label | Annotation (s) | Prediction | Status | Pred (s) |
|---|---|---:|---|---|---:|
| event_0001 | made | 19.000 | ev_0001 | made | 19.495 |
| event_0002 | missed | 44.000 | ev_0002 | missed | 44.150 |
| event_0003 | missed | 68.000 | ev_0003 | uncertain | 68.544 |
| event_0004 | missed | 77.000 | ev_0004 | uncertain | 77.750 |
| event_0005 | made | 88.000 | ev_0005 | made | 88.343 |
| event_0006 | missed | 112.000 | ev_0006 | missed | 112.317 |
| event_0007 | missed | 122.000 | ev_0007 | missed | 122.717 |
| event_0008 | made | 144.000 | ev_0008 | made | 144.374 |
| event_0009 | made | 163.000 | ev_0009 | made | 163.023 |

Predictions outside evaluated segments (not counted): 0. Segments not evaluated (review incomplete): none.

## Matching strategy

Only segments with a completed annotation review are evaluated. Predicted and annotated events are compared on anchor_sec. Pairs within the tolerance are assigned 1:1 by an optimal assignment (Hungarian algorithm) that first maximizes the number of matches and then minimizes the total absolute time error; no event is matched twice. Made metrics use predicted 'made' against annotated evaluable 'made'; a predicted 'made' left unmatched but within tolerance of an annotated 'uncertain' or 'not_evaluable' event is ignored (neither TP nor FP). Predicted 'missed'/'uncertain' are never made predictions. The confusion summary matches all annotated events with all predicted events the same way. Undefined ratios are null with an explanation.
