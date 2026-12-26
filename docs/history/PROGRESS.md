# Progress

Normative source: `docs/history/BasketVision_AI_MVP_Spec.md` version 1.0 (2026-10-12).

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
| 010 — Hoop ROI per scene | Completed; approved | 2026-10-13 | 132 tests pass; 20 Claude-draft ROIs on `segment_01` accepted by the user as-is (visible 43.1 s, not visible 8.5 s, unknown 8.4 s); hoop lost in some frames during camera motion (known, TASK 011) |
| 011 — Hoop propagation | Completed; approved | 2026-10-13 | 143 tests pass; segment_01 unknown 8.41 s → 1.67 s, box 43.09 s → 49.82 s, no manual visible time lost; leave-one-out 16/18, median 2.0 px |
| 012 — Ball tracking and gap handling | Completed; approved | 2026-10-13 | 158 tests pass; segment_01 ball observed 46%, interpolated 6%, missing 48% (detector misses); 35 static FP tracks separated; competing tracks 0.23 s |
| 013 — Candidate shot windows | Implemented; candidates reviewed by the user | 2026-10-13 | 171 tests pass; segment_01: 5 candidates, both annotated shots covered (2/2), 3 extras confirmed by the user as non-shots (inbound, play in the paint, stoppage) |
| 014 — Temporal classification rules v1 | Completed; approved | 2026-10-13 | 181 tests pass; segment_01: made (0.88), missed (0.69), 3× not_a_shot — 5/5 agree with the user's labels (thresholds set on these 2 shots: a check, not a validation) |
| 015 — Event fusion, schema and de-duplication | Completed; approved | 2026-10-13 | 205 tests pass; segment_01 events.json: ev_0001 made (anchor 19.52 s, observed rim crossing), ev_0002 missed (anchor 44.15 s, closest observed approach); release null; 3 candidates discarded |
| 016 — Metrics and matching | Completed; baseline approved | 2026-10-13 | 215 tests pass; segment_01 baseline: made TP 1 / FP 0 / FN 0, time error +0.52 s; missed→missed; n=1 made shot, not an estimate |
| 017 — Clip generator | Completed; approved | 2026-10-13 | 220 tests pass; clips now 5 s before / 2 s after (D024): made ev_0001 14.52–21.52 s, frame-aligned, anchor at 4.97 s; debug missed clip; checks passed |
| 018 — Montage generator | Completed; approved | 2026-10-13 | 226 tests pass; highlights.mp4 = ev_0001 (14.52–21.52 s), 6.98 s, original resolution; merging/audio/empty case covered by tests; built in 3.9 s |
| 019 — Debug overlay and review UI | Completed; approved | 2026-10-13 | 233 tests pass; debug_segment_01.mp4 (1,996 frames) checked at anchors and a rejected candidate; review app works on the real run; reviewed_events.json separate, bound by SHA-256 |
| 020 — Comparative report and decision gate | Completed; gate passed (D027) | 2026-10-13 | `docs/history/tasks/020-decision-report.md`; recommends B (label the rest of the 2:55 video, widen the pilot segment to 0–175 s) then TASK 021 on the whole video |
| 020A — Basketball detector comparison | Completed; approved (D030) | 2026-10-13 | v13 offline, 56 vs 102 ms/frame; same decisions on segment_01 with fewer false candidates (3 vs 5); rim and jump-shot not reliable |
| 020B — Whole-video preparation | Completed; hoop draft approved, 9 shots annotated by the user | 2026-10-13 | segment widened to 0–175 s; 20 draft hoop keyframes; hoop located 142.3 of 175 s, leave-one-out median 2.5 px |
| 021 — Whole-video run | Completed; approved | 2026-10-13 | 243 tests pass; basketball v13: made TP 4 / FP 0 / FN 0, 5/5 missed shots found (3 missed, 2 uncertain); COCO: made 3/4 (event_0008 uncertain); highlights 28.0 s |

| 022 — Packaging and handoff | Completed; approved | 2026-10-13 | 248 tests pass; `basketvision run` + Roboflow `models fetch`; clean-checkout run reproduces TASK 021 exactly (9/9 events, made 4/0/0) in 42.5 min; README, CLAUDE.md, extension plan |
| 023 — Contracts, roster and schema 1.1 | Completed; approved (with its three assumptions) | 2026-10-13 | 284 tests pass; `roster.json` 1.0 + editor in the annotation app; ground truth 1.1 and `events.json` 1.1 (shooter); all real 1.0 files reload byte-identical; scope extension D033 |
| 024 — Player and jersey-number probe | Completed (label-free); approved; GATE: team + number (D035) | 2026-10-13 | 295 tests pass; 1,467 frames, 56 ms/frame; 11 `player*` boxes per frame (p50); number boxes 14–119 px high, p50 30 px, 76–77% ≥ 24 px, 93–98% inside a player box; numbers ≥ ~25 px legible by eye; two clearly distinct jerseys |
| 025 — Ground truth for teams and shooters | Completed; approved | 2026-10-13 | 307 tests pass; ground truth 1.1 complete: 9 shooters (A 4, B 5, all numbered; 2 numbers added by the user, not legible at release); 300 crops reviewed (A 105, B 89, referee 44, not evaluable 36, other 26); 8/300 drafts changed, no A↔B swap |
| 026 — Player tracking | Closed as fragments (D038): identity switches found by the user; trackers kept as fragment source | 2026-10-14 | 318 tests pass; ByteTrack 137 tracks / 4 cross-team switches; appearance tracker 199 tracks / 3 cross-team switches (crop-label check); shooter fragmentation at the jump |
| 028 — Jersey-number reading (brought forward, D038) | Completed (option 1, D039); approved | 2026-10-14 | 336 tests pass; 200 crops reviewed; detector ≥ 0.7 + closed set per jersey (oracle): single 68 correct / 0 wrong of 125, vote 50 / 2 of 62 window crops; navy 16 / 0 (was 16 / 11); yellowness image dropped |
| 030 — Fusion, review and outputs | Completed; approved | 2026-10-15 | 363 tests pass; `run --enrolment --player-list` adds the player stages (D043); events 1.1 with shooters; review app corrects the shooter; full run `artifacts/runs/task_030_run` (~50 min) reproduces TASK 021 events and TASK 029 shooters |
| 031 — Whole-video run, report and gate | Completed; GATE: waiting for the user's decision | 2026-10-15 | 363 tests pass; `docs/PILOT_REPORT.md`; full run `task_030_run` (≈ 50 min, player stages ≈ 7 min); in-sample: crops team 229 / 10 wrong / 18 abstained of 257, number 50 / 5 / 38 of 93; shooters team 7 / 0 / 2, number 4 / 0 / 5; recommends A: a second game out of sample, player list from the roster |
| 029 — Shooter attribution | Completed; approved by the user | 2026-10-14 | 360 tests pass; on the 9 annotated shots (in-sample): team 7 correct / 0 wrong / 2 null, number 4 / 0 / 5; two D040 fixes (tentative tracks, take time); `artifacts/runs/task_029_shooters/` |
| 027 — Player identity on the whole video (revised, D038) | Completed; gate passed (D040, D041) | 2026-10-14 | 354 tests pass; reference run `task_027_tracked_identities_v2` (3 consecutive checks, carry ≤ 1 s): team 230 / 9 wrong, number 56 / 5 wrong of 93, shooter in 4 of 8 test shots; earlier: list confirmed (A 0, 2, 3, 6, 11 / B 00, 4, 22, 34, 64); fragments: team 209 / 257 correct, number 59 / 5 wrong of 93, shooter in 4 of 8 test shots; number in the tracking loop (D040): team 230 / 9 wrong, number 59 / 6 wrong, shooter in 6 of 8 |
| 032 — New trackers and ReID | Completed; ReID adopted (D045) | 2026-12-26 | `docs/history/tasks/032-trackers-reid.md`; colour gate + ReID cost: crop numbers 57 right / 4 wrong (was 50 / 5), shooters unchanged; environment upgraded (D044) |

## Current checkpoint

Teams/players extension: approach changed to identity by team + jersey
number (D038, roadmap §3a of the extension spec). TASK 028 (number reading,
`docs/history/tasks/028-jersey-number-reading.md`) is approved (D039). TASK 027
revised (`docs/history/tasks/027-player-identity.md`): identities computed
(`artifacts/runs/task_027_identities/`) and measured against the 300
identity crops reviewed by the user (`artifacts/runs/task_027_identities_eval/`).
The user then asked for the number in the tracking loop (D040):
`artifacts/runs/task_027_tracked_identities/`; compared with Roboflow's
notebook, point 1 applied (3 consecutive checks, carry ≤ 1 s, readings in
the overlay): `artifacts/runs/task_027_tracked_identities_v2/`. Roboflow's
fine-tuned SmolVLM reader measured on the 200 number crops (D041): worse
than EasyOCR and ~135× slower, not adopted. TASK 027 closed on 2026-10-14 (EasyOCR kept, reference identities
`artifacts/runs/task_027_tracked_identities_v2/`). TASK 029 (shooter
attribution, `docs/history/tasks/029-shooter-attribution.md`) done:
`artifacts/runs/task_029_shooters/` (approved). TASK 030
(`docs/history/tasks/030-fusion-review-outputs.md`) done: full run with shooters
`artifacts/runs/task_030_run/` (approved). TASK 031
(`docs/history/tasks/031-pilot-decision-report.md`) is the extension's decision report:
it recommends a second game, out of sample, with the player list from the
roster; **mandatory human gate**, nothing starts before the user decides. The user has
no second game and asked to show the whole flow on this one: TASK 032 puts ReID
in the pipeline (D045) and players and shooter in the debug video.

## Future tasks

None planned until the TASK 031 gate is decided (see its §6 backlog and §7
recommendation).

Backlog outside the extension: points via court keypoints, fine-tuning (needs
approval), robust re-identification, more games, faster hoop leave-one-out.
