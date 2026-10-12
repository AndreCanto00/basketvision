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
| 009 — Ball detector benchmark | Completed (label-free); recommendation awaiting approval | 2026-10-12 | 3 variants on 351 + 1,996 frames; crop + 704×1248 doubles ball presence around shots at 2× cost; no precision/recall without labels |

## Current checkpoint

TASK 009 is complete without manual ball boxes, as the user requested
(record: `docs/TASKS/009-ball-benchmark.md`, report:
`artifacts/benchmarks/task_009_label_free/benchmark_report.md`):

- `models benchmark` compares `full_576`, `crop_576` (game picture only) and
  `crop_704x1248` on the whole source at 2 fps and on every native frame of
  `segment_01`, with overlay videos and zoomed crop sheets.
- Cropping costs nothing and removes player-UI and most floor-mark false
  positives; 704×1248 raises ball presence around the annotated shots (made:
  66 % of frames, longest gap 0.38 s) at ≈95 ms/frame on MPS, but adds static
  (bench object) and multi-ball false positives.
- Visual spot checks: ≥0.5 confidence boxes look like the ball; 0.3–0.5 about
  half; <0.3 mostly not. 15 fps keeps gaps close to 30 fps.
- All figures are label-free proxies; no precision/recall is claimed.

Awaiting approval of the recommendation (crop, 704×1248 input, ≥0.5 confident
and 0.3–0.5 candidate, 15 fps). Next per spec: TASK 010 hoop ROI per scene.
