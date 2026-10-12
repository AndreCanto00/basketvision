# Progress

Normative source: `BasketVision_AI_MVP_Spec.md` version 1.0 (2026-10-12).

| Task | Status | Updated | Evidence |
|---|---|---|---|
| 001 — Bootstrap repository and environment | Completed; approved | 2026-10-12 | `uv sync --locked`: pass; CLI help: pass; unit tests: 5 passed |
| 002 — Video inspect and input validation | Completed; approved | 2026-10-12 | Full suite: 11 passed; real MP4 report generated and checksum verified |
| 003 — Frame sampler and contact sheet | Completed; approved | 2026-10-12 | Full suite: 19 passed; real 30 s sample and labeled contact sheet verified |
| 004 — Streamlit segment selector | Completed; approved | 2026-10-12 | Real pilot `segment_01`: 4.000–64.000 s, easy, schema-valid and complete |
| 005 — Segment extraction | Completed; approved | 2026-10-12 | Precise 60.000 s MP4, duration error 0.000 s, mapping and full decode verified |
| 006 — Manual ground-truth annotation | Completed; approved | 2026-10-12 | 2/2 real events reviewed; pilot segment complete; 63 tests pass |
| 007 — Model and license inventory | Blocked on C1 terms approval | 2026-10-12 | One domain RF-DETR selected for all detections; no downloads |

## Current checkpoint

TASK 007 completed its revised research deliverables after the user selected
RF-DETR:

- Selected single detector: versioned Roboflow Universe model
  `basketball-player-detection-3-ycjdo/18`, an RF-DETR NAS detector with `ball`
  (the domain equivalent of the COCO `sports ball` role), `player`, `rim`,
  `referee`, and six other basketball classes.
- The user directed one RF-DETR pass for ball, players, and all remaining
  detections. YOLO is excluded and will not be installed or downloaded.
- Official `RFDETRSmall` remains documented only as an inactive contingency,
  not a planned second model.
- Universe reports aggregate mAP@50 88.2%, precision 93.1%, and recall 78.8%
  for a 654-image project; it publishes no per-class result or validation
  protocol, so these are not BasketVision performance claims.
- Project/dataset CC BY 4.0, RF-DETR/inference Apache-2.0 terms, COCO image
  caveats, and Roboflow service-plan restrictions are recorded separately in
  `docs/MODEL_LICENSES.md`.
- The proposed local route is a pinned `inference-models` Core ML package when
  provider metadata confirms availability, otherwise CPU.
- Manual hoop ROI remains normative even with a `rim` class; event-like model
  labels cannot prove a made shot.
- No ML package, weight, dataset, model cache, inference, or training action
  occurred.
- Pinned PyPI versions, publishing commits, and wheel hashes matched official
  metadata; 12/13 source URLs returned HTTP 200 to `curl`, with only Universe
  rejecting the non-browser client while remaining browser-accessible.
- `uv lock --check` passed and the existing suite remains green: 63 tests in
  3.71 seconds.

TASK 007 is blocked at the mandatory license/access gate. TASK 008 has not
started. C1 needs explicit acceptance of attribution, authenticated package
retrieval, and applicable Roboflow plan terms. No approval for C2 or YOLO is
being requested.
