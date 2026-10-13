# Task 020A — Basketball detector comparison

## Authorization and scope

Approved at the TASK 020 gate (D027) and confirmed by the user on 2026-10-13:
use the Roboflow Universe project `roboflow-jvuqo/basketball-player-detection-3-ycjdo`;
version 13 because version 18 is cloud-only ("No rimani sulla 13 e procedi",
D029). Environment fixed in the project (D028). Compare it with the current
COCO detector on the same frames: ball, rim against the approved hoop track,
jump-shot against the annotated releases, and the full event chain.

## Implementation

- `models/adapters/roboflow_inference.py` (adapter `roboflow_inference`):
  loads the Roboflow package offline from the verified project cache
  (`models/cache/basketball_rfdetr_v13/13/`, pinned SHA-256), maps class names,
  keeps only configured classes, CPU fallback. Entry `basketball_rfdetr_v13` in
  `configs/models.yaml` (floor 0.15 for the comparison; classes ball, rim,
  player-jump-shot, ball-in-basket, player).
- `configs/ball_tracking_basketball.yaml`: TASK 012 tracking with
  `ball_class: ball` and this detector; tracking thresholds unchanged (not
  re-tuned).
- `evaluation/detector_comparison.py`: `ball_coverage`, `rim_vs_hoop` (a rim
  box matches when its centre lies inside the approved hoop box enlarged by
  0.25 rim widths), `jump_shot_vs_releases`, `frame_alignment`, `latency_ms`.
- 9 new unit tests (adapter with a fake model, comparison functions);
  242 tests pass.

## Runs (all on MPS, same decoded frames for both detectors)

| Run | Frames | Wall time | Mean latency |
|---|---:|---:|---:|
| basketball v13, segment_01 | 1,996 | 2.3 min | 57 ms |
| basketball v13, whole video 0–175 s | 5,910 | 6.6 min | 56 ms |
| current COCO, whole video 0–175 s | 5,910 | 11.1 min | 102 ms |

The whole-video runs use a scratch segment file (0–175.18 s) outside
`data/annotations`; the annotations were not changed.

## Results

### Ball (label-free; share of frames with a ball box, longest gap)

| Scope | Current ≥0.3 | Current ≥0.5 | Basketball ≥0.3 | Basketball ≥0.5 |
|---|---|---|---|---|
| whole video | 57%, 1.8 s | 39%, 4.2 s | 60%, 3.4 s | **48%**, 4.0 s |
| segment 4–64 s | 62%, 1.5 s | 39%, 2.5 s | 55%, 3.4 s | 43%, 4.0 s |
| rest 64–175 s | 52%, 1.8 s | 37%, 4.2 s | **61%, 1.6 s** | **49%, 2.8 s** |
| made-shot window 17–20 s | 56%, 0.60 s | 46%, 1.13 s | **68%, 0.33 s** | **51%, 0.43 s** |
| missed-shot window 41–45 s | **55%, 0.67 s** | 30%, 1.40 s | 43%, 1.07 s | 31%, 1.20 s |

The current model's share includes static false positives (bench object,
floor marks: 35 static tracks in TASK 012).

### Full chain on segment_01 (manual hoop track unchanged)

| | Current (TASK 012–016) | Basketball v13 |
|---|---|---|
| Ball observed / interpolated / missing | 46% / 6% / 48% | 49% / 6% / 46% |
| Static tracks; seconds with competing ball tracks | 35; 0.23 s | **14**; 1.88 s |
| Made window: missing / longest gap | 1.13 s / 1.13 s | **0.73 s / 0.33 s** |
| Missed window: missing / longest gap | 1.53 s / 1.30 s | 1.83 s / 1.03 s |
| Candidates (false ones) | 5 (3) | **3 (1)** |
| Decisions vs labels | 5/5 | 3/3 |
| Events; made TP / FP / FN; time error | made + missed; 1/0/0; +0.52 s | made + missed; 1/0/0; +0.50 s |

Same outcome with fewer false candidates and no bench-object false positive;
more ambiguity between simultaneous ball tracks.

### Rim vs the approved hoop track (segment_01, 1,648 frames with a hoop box)

Rim confidences are low: median 0.23, 90th percentile 0.42.

| Floor | Hoop frames with a matching rim | Rim boxes not matching the hoop | Rim on "not visible" frames (298) | Rim on "unknown" frames (50) |
|---|---:|---:|---:|---:|
| 0.15 | 53% | 599 | 221 | 34 |
| 0.30 | 21% | 102 | 76 | 9 |
| 0.50 | 2% | 27 | 7 | 0 |

When it matches, the rim is accurate (centre error median 0.04–0.05 rim
widths). Visual check: correct on the hoop at 38 s and 50 s; missed at 30 s
and 58 s; with the camera at mid-court (8 s) it labels the red scorer's table
and small objects as rim. After 64 s: rim ≥0.3 in 1,364/3,746 frames.

**Verdict:** not a replacement for the manual hoop keyframes; usable at most
as proposals checked by propagation and by the user.

### Jump shot and ball-in-basket

- `player-jump-shot` near the annotated releases (18 s, 42 s): only 1–2
  frames ≥0.3 (18.48 s, 42.88–42.92 s), none ≥0.5; 31 frames ≥0.3 elsewhere in
  the segment. Whole video ≥0.5: 39.2, 87.5, 111.1, 119.9–120.7, 121.5–121.9,
  143.3 s (unannotated: cannot be judged yet).
- `ball-in-basket`: no detection ≥0.3 in the whole video.

**Verdict:** neither is usable as release time or made evidence on this
footage.

## Interpretation

- **Ball:** the basketball model is at least as good for the pipeline (same
  decisions, fewer false candidates, no static bench false positive, shorter
  gaps on the made shot and after 64 s) and 45% faster; worse on the missed
  shot's window and with more simultaneous ball tracks. Two shots cannot
  separate these effects from chance.
- **Rim / jump shot / ball-in-basket:** not reliable enough here; the manual
  hoop keyframes stay, the release stays null.

## Proposal (requires approval)

1. Make `basketball_rfdetr_v13` the ball detector for the next steps (the COCO
   model stays available and comparable), keeping TASK 012 tracking.
2. Use its rim detections only as **proposals** for the hoop keyframe draft of
   0–4 s and 64–175 s, which the user then corrects (step B of TASK 020).
3. Then step B: the user annotates the shots of 0–4 s and 64–175 s; run the
   whole video (TASK 021) with both detectors and measure on all shots.

## Status

IMPLEMENTED — results awaiting the user's decision.
