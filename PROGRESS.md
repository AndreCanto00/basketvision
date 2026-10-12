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

## Current checkpoint

TASK 009 is approved and its recommendation is applied (D015):

- `configs/models.yaml`: input 704×1248, floor 0.3, confident ≥0.5.
- `models predict --roi 115,109,2089,1220` crops to the game picture; boxes
  stay in full-frame coordinates. Verified on the 351 whole-source frames:
  ball ≥0.3 in 199 frames (57 %), ≈98 ms per frame on MPS.
- `configs/benchmark.yaml` keeps its own 0.15 floor and explicit 576×576
  variants; explicit 576×576 was checked to match the previous default
  exactly on 4/4 frames.
- 119 tests pass.

Next proposed step (not started): TASK 010 — per-scene hoop ROI in
Streamlit, needed because the COCO model has no rim class.
