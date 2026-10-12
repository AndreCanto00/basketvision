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
| 007 — Model and license inventory | Closed; superseded by D012 | 2026-10-12 | User selected official RF-DETR Medium (Apache-2.0) at the gate; C1 not acquired |
| 008 — Model registry, adapter and cache | Completed; approved | 2026-10-12 | 102 tests pass; Medium weights MD5/SHA-256 verified; offline MPS smoke run on 351 frames of the full source |
| 009 — Ball detector benchmark | Completed (label-free); approved; operating point applied (D015) | 2026-10-12 | 3 variants on 351 + 1,996 frames; crop + 704×1248 doubles ball presence around shots at 2× cost; no precision/recall without labels |
| 010 — Hoop ROI per scene | Implemented; Claude draft ROIs awaiting user review | 2026-10-12 | 132 tests pass; app verified read-only on real data; render verified on real segment with a throwaway test ROI |

## Current checkpoint

TASK 010 is implemented (record: `docs/TASKS/010-hoop-roi.md`). At the user's
request Claude prepared 20 draft ROIs for `segment_01` (annotator
`claude-draft`; visible 43.1 s, not visible 8.5 s, unknown 8.4 s during fast
pans) and a check video `artifacts/runs/hoop_check/segment_01_draft.mp4`.
The user now reviews and corrects them:

1. `uv run streamlit run apps/hoop_roi_app.py` — mark hoop keyframes for
   `segment_01` (box + left/right, or not visible) with validity intervals.
2. `uv run basketvision hoop render --segment segment_01 --out
   artifacts/runs/hoop_check/segment_01.mp4` — review the overlay.

The camera follows play, so expect several keyframes (the right hoop is in
view around 19 s, the left one around 30 s). Unannotated time stays unknown.
Next after approval: TASK 011 hoop propagation and drift checks.
