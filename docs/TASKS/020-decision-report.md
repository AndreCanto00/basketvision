# TASK 020 — Comparative report and decision gate

Date: 2026-10-13. Authorized by the user after approving TASK 019 ("proseguiamo
con task 20"). This is a decision report with risks and technical estimates,
**not a product promise**. It ends at a mandatory human gate: one direction is
proposed and nothing beyond it starts without approval. No fine-tuning has
been or will be started automatically.

## 1. Scope of the evidence

| Item | Value |
|---|---|
| Source | `data/raw/game.mp4`, 175.18 s (2:55), 2204×1484 screen recording, VFR ≈33 fps nominal 60, no audio |
| Annotated scope | **one** pilot segment, `segment_01` 4–64 s (easy), selected in `short_video_pilot` mode (D-records of TASK 004) |
| Annotated events | **2 shots**: 1 made (release 18 s, rim 19 s), 1 missed (release 42 s, anchor 44 s); whole-second resolution |
| Not annotated | 0–4 s and 64–175 s (≈ 63% of the video) |
| Spec requirement not met | "three segments (easy/medium/hard)": the 2:55 source allowed only the pilot segment; medium/hard have no data |

Everything below is measured on this scope. With two shots, any ratio is an
anecdote, and the TASK 014 thresholds were set on these same two shots.

## 2. Pipeline status

| Stage | Task | Status | Main mechanism |
|---|---|---|---|
| Video inspection, PTS sampling, segments, annotation | 002–006 | approved | FFmpeg/ffprobe, Streamlit |
| Ball detector | 007–009 | approved | RF-DETR Medium COCO (Apache-2.0), crop + 704×1248, floor 0.3 (D012, D015) |
| Hoop ROI | 010 | approved | manual keyframes per scene (20 for 60 s, Claude draft accepted by the user) |
| Hoop propagation | 011 | approved | NCC template matching, drift guard (D017) |
| Ball tracking | 012 | approved | camera-compensated linking, confidence-gated gaps (D018) |
| Shot candidates | 013 | reviewed | rim-normalized geometry triggers (D019) |
| Classification rules | 014 | approved | observed rim crossing / bounce / exit (D020) |
| Events, metrics | 015–016 | approved | validated `events.json`, optimal 1:1 matching (D021, D022) |
| Clips, montage | 017–018 | approved | frame-accurate re-encode, single-pass montage (D023–D025; window 5 s / 2 s, D024) |
| Debug overlay, review app | 019 | approved | per-frame decision video, `reviewed_events.json` (D026) |

233 automated tests (unit, synthetic end-to-end, Streamlit AppTest) pass.

## 3. Results on `segment_01`

### Ball detector (label-free benchmark, TASK 009)

| Variant | MPS latency mean | Frames with ball ≥0.3 (dense) | Made shot: ball present / longest gap | Missed shot: ball present / longest gap |
|---|---:|---:|---|---|
| full frame 576² | 45 ms | 35% | 50% / 0.88 s | 21% / 1.43 s |
| crop 576² | 44 ms | 41% | 55% / 0.95 s | 35% / 1.20 s |
| **crop 704×1248 (chosen)** | **95 ms** | **62%** | **66% / 0.38 s** | **49% / 0.67 s** |

No ball boxes are labelled: these are coverage proxies, not precision/recall.

### Tracking and geometry

| Stage | Measure | Value |
|---|---|---|
| Hoop (TASK 011) | time with hoop box / unknown | 49.8 s / 1.7 s of 60 s (manual alone: 43.1 s / 8.4 s) |
| Hoop | leave-one-out keyframe agreement | 16/18, median 2.0 px |
| Camera motion | vs hoop motion | median 1.1 px/frame, p95 4.1 px |
| Ball (TASK 012) | per-frame ball observed / interpolated / missing | 46% / 6% / 48% |
| Ball | static false-positive tracks separated; competing tracks | 35 tracks; 0.23 s |
| Candidates (TASK 013) | candidates; annotated shots covered | 5; 2/2 |
| Rules (TASK 014) | decisions vs user labels | 5/5 (1 made, 1 missed, 3 not a shot) |

### Event metrics (TASK 016, tolerance 3 s)

| Scope | Annotated made | TP | FP | FN | Precision | Recall | Time error |
|---|---:|---:|---:|---:|---:|---:|---:|
| segment_01 (easy) | 1 | 1 | 0 | 0 | 1.00 | 1.00 | +0.52 s |
| medium / hard | – | – | – | – | null | null | – |

Confusion: made→made, missed→missed; no unmatched event. **n = 1 made shot:
this demonstrates an end-to-end working pipeline, not its accuracy.**

## 4. Failure modes observed (with where to see them)

All timestamps are source seconds; the debug video is
`artifacts/exports/task_019_debug/debug_segment_01.mp4`.

1. **Detector misses the ball in flight** — the main bottleneck. During the
   missed shot's flight (41.58–42.85 s) there is one weak detection (0.39) in
   39 frames; before the made shot (16.85–18.12 s) four detections ≤ 0.33 in
   56 frames. The rules only work because the ball is seen again near the
   rim. A shot whose flight *and* rim contact are unseen cannot produce a
   candidate.
2. **Manual hoop position** — 20 keyframes for 60 s of a panning camera; the
   hoop is lost when it leaves the frame or the camera zooms. It does not
   scale beyond a few minutes without an automatic rim detector.
3. **2D ambiguity** — three candidates where the ball is "near the rim" only
   in the image (inbound at 21.6 s, play in the paint at 36.6 s, ball with the
   referee at 49 s); rejected by `never_above_rim`, but a ball passing in front
   of the rim at rim height could pass as a crossing.
4. **Ball held still** — 49.5–52.9 s, the referee holds the ball: classified
   `static`, so that time is "missing".
5. **Release not observed** — `shot_release_sec` is always null; the missed
   shot is anchored on the closest observed approach (declared).
6. **Thresholds fitted to two shots** — the missed shot's deciding crossing is
   0.23 rim widths beyond the rim threshold (≈ 21 px); its bounce and exit
   agree, but the margin is small.

## 5. Good and bad examples

| Example | Time (s) | What to look at |
|---|---|---|
| Good: made shot tracked to the rim, observed crossing at 0.09 rim widths | 18.2–20.2 | debug video; `artifacts/exports/task_017_clips/made/` |
| Good: missed shot — bounce up 1.16 w, falls outside the rim | 43.6–45.5 | debug video; `debug_missed/` clip |
| Good: bench object and floor marks rejected as static | 28–37, 58–62 | purple boxes in the debug video |
| Good: hoop followed through pans (+6.8 s vs manual) | 5.1–6.2, 12.4–14.3 | `artifacts/runs/task_011_hoop_track/hoop_track.mp4` |
| Bad: ball invisible during the missed shot's flight | 41.6–42.9 | debug video: status "missing" |
| Bad: hoop half out of frame, propagated to the edge | 23.3 | hoop track video (user's screenshot, TASK 011) |
| Bad: ball held by the referee classified static | 49.5–52.9 | debug video |

## 6. Computational cost (Apple M4 Pro, 24 GB, MPS)

| Step | Measured on segment_01 (60 s, 1,996 frames) | Estimate for the whole 175 s |
|---|---|---|
| Ball detection + camera motion (every native frame) | 3.9 min (≈102 ms/frame, peak RSS 1.2 GB) | ≈ 11 min native, ≈ 5 min at 15 fps (D015) |
| Hoop propagation (+ leave-one-out + video) | ≈ 3 min | ≈ 8 min (≈ 1 GB RAM per 60 s held in memory) |
| Ball tracking (without / with video) | seconds / 1.6 min | seconds / ≈ 5 min |
| Candidates, rules, fusion, evaluation | seconds (+ clips) | seconds |
| Clips / montage / debug video | 6 s / 3.9 s / 42 s | proportional to events / highlights / ≈ 2 min |

The whole 2:55 source is cheap to process; no chunking is needed for it.
The human cost is larger: hoop keyframes (≈ 20 per minute of footage, drafted
by Claude, corrected by the user) and shot annotations.

## 7. Licenses and assets

| Asset | License | Note |
|---|---|---|
| RF-DETR Medium COCO weights + `rfdetr` 1.11.2 | Apache-2.0 | verified SHA-256, offline cache |
| PyTorch, torchvision, transformers, supervision, NumPy, SciPy, Pillow, Pydantic, PyYAML, Streamlit | permissive (BSD/MIT/Apache) | `docs/DEPENDENCY_LICENSES.md` |
| certifi | MPL-2.0 | file-level copyleft only if modified |
| opencv-python-headless 4.14 | Apache-2.0 + bundled FFmpeg with GPL x264/x265 | matters only when redistributing the wheel |
| FFmpeg/ffprobe 8.1.1 (Homebrew) | GPL-3.0-or-later build | separate executables, out of process |
| Roboflow Universe basketball model (C1, not acquired) | CC BY 4.0 + platform terms | has `ball` and `rim` classes; would need explicit acceptance |

Videos, annotations, weights and generated artifacts are never committed.

## 8. Backlog of options

| | Option | Expected benefit | Prerequisite | Effort (estimate) | Main risk | Measurable today? |
|---|---|---|---|---|---|---|
| A | Tune the rules | small: the rules already agree 5/5; gains only on cases not yet seen | more labelled shots | low (hours) | over-fitting two shots | **no** |
| B | More labelling | makes every other option measurable; exposes new failure modes | user time | user: ≈ 30–60 min (shots on 0–4 s and 64–175 s + hoop keyframe review); Claude: hoop draft, runs, report | annotation inconsistency (whole-second times) | – |
| C | Another pretrained model (e.g. the Universe basketball model with a rim class, or RF-DETR Large) | could raise in-flight ball recall and remove manual hoop keyframes | license acceptance; labels to compare | medium (1–2 days) | license/terms; domain mismatch; slower | **no** (no labels to compare) |
| D | Video classifier on candidate windows | could decide made/missed from appearance when the ball is unseen | many labelled shots (hundreds) | high | data needs far beyond one 2:55 video | no |
| E | Fine-tuning the detector | best long-term recall on this camera | ball-box labels (hundreds–thousands), explicit approval | high | over-fitting one game; labelling cost | no |

## 9. Recommendation (requires approval)

**Direction B — more labelling, on the rest of this video, then run the
whole 2:55 through the existing pipeline (TASK 021).**

Why: every other option's benefit is currently unmeasurable — with one made
shot, a better detector (C) or tuned rules (A) cannot be distinguished from
the current ones. Annotating the remaining 115 s (0–4 s and 64–175 s) costs
the user well under an hour, and the processing cost of the whole video is
minutes. It also matches the user's request to test
on the whole 2:55.

Proposed concrete steps (each with its own STOP):

1. **Segment:** widen the single pilot segment to the whole video,
   `segment_01` = 0.0–175.18 s (checked: `short_video_pilot` accepts exactly
   one segment of 60–300 s, and standard mode needs three 2–5 min segments,
   impossible in 2:55). The existing annotations (18 s, 42 s) stay valid; the
   segment review must be marked complete again after step 3. Consequence:
   one difficulty label for the whole video, so no easy/medium/hard split.
   (Alternative, not recommended now: change the schema to allow several
   pilot segments — a schema decision of its own.)
2. **Hoop keyframes 0–4 s and 64–175 s:** Claude drafts them (as for segment_01); the
   user corrects them in `apps/hoop_roi_app.py`.
3. **Shot annotations 0–4 s and 64–175 s:** the user marks every shot (made/missed,
   release, rim crossing) in `apps/annotation_app.py`.
4. **TASK 021 on the whole video:** run detection → tracking → candidates →
   rules → events → evaluation → clips → montage → debug video on the whole
   video; report with the error list.
5. **Next gate:** with those results decide between A (if errors are rule
   errors) and C (if they are detector misses or the hoop burden dominates);
   D and E stay out of scope until there are hundreds of labelled shots.

Optional extension of B (not required now): label ball boxes on ≈ 150 frames
around the shots to measure the detector's in-flight recall directly — the
number that would justify C or E.

## 10. Risks

- The rest of the video may contain few shots; even then, metrics stay
  anecdotal (the report will say so).
- The rules were fitted to two shots; new shots may expose failures (that is
  the purpose).
- Hoop keyframes are the largest manual cost; if the camera behaves very
  differently after 64 s, the draft may need many corrections.
- Annotations at whole seconds limit the timing analysis to ≈ ±0.5 s.
- No difficulty breakdown: the 2:55 source fits only one pilot segment.

## Gate

Decision requested from the user: approve direction **B** (steps 1–4), or
choose another option from §8. Nothing beyond this report starts before that.

## User decision — 2026-10-13 (D027)

After reading Roboflow's articles on basketball player identification and on a
shot evaluator, the user approved: acquiring the 10-class basketball RF-DETR
(C1) and comparing it with the current detector and the manual hoop on the
whole video (task 020A), then labelling (B) and rule tuning (A) with ideas from
the shot evaluator (fall speed after the rim, rim bounces, trajectory toward
the rim, release from pose). Teams and players are wanted later, as a scope
extension. Status: **gate passed**.

