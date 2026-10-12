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
| 008 — Model registry, adapter and cache | Completed; awaiting approval | 2026-10-12 | 102 tests pass; Medium weights MD5/SHA-256 verified; offline MPS smoke run on 351 frames of the full source |

## Current checkpoint

TASK 008 is complete (record: `docs/TASKS/008-model-registry.md`):

- Git repository initialised; baseline commit of the approved TASK 001–007
  state, then 008-pre (shared utilities, CLI errors, lint), 008a (registry,
  adapter contract, verified cache) and 008b (RF-DETR Medium adapter).
- Active detector: official `RFDETRMedium` COCO checkpoint from
  `rfdetr==1.11.2`, Apache-2.0 code and weights (D012). Weights are fetched
  only by `models fetch --accept-license`, verified by size/MD5/SHA-256, and
  loaded offline (D013).
- A TASK 003 sampler defect (flat FFmpeg `select` expression failing above
  ~100–150 frames) was found while sampling the full source and fixed with a
  regression test.
- Smoke run on the full 2:55 source at 0.5 s (351 frames, MPS): mean 46 ms per
  frame, `sports ball` in 229/351 frames (median confidence 0.24), a plausible
  true positive on the annotated made shot at 19.0 s, and recurring static
  false positives on railing fixtures. Qualitative only — no ball boxes exist.

Next proposed step (not started): TASK 009 ball-detector benchmark, which
first needs a small manually labelled set of ball boxes.
