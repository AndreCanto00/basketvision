# TASK 012 — Ball tracking and gap handling

## Authorization and scope

Started on 2026-10-13 after the user approved TASK 011 and asked to proceed
("lasciamo così e proseguiamo"). Goal: link ball detections over time, fill
only limited gaps, penalize implausible jumps, keep observed/interpolated
flags, never fabricate visual evidence. No ball labels exist, so evaluation is
label-free (D014): no precision/recall is claimed. Only one pilot segment
exists (the spec's "three segments" is not available on the 2:55 source).

## Implementation (D018)

- `configs/ball_tracking.yaml`: `detection` (models config, content ROI,
  camera-motion downscale) and `tracking` thresholds.
- `basketvision ball detect --segment ID --out DIR`
  (`tracking/segment_detect.py`): one FFmpeg decode of every native segment
  frame feeds the approved detector (D015: crop + 704×1248, floor 0.3) and
  `tracking/camera_motion.py` (phase correlation of the grayscale content
  picture at 1/4 size). Writes `segment_detections.json`, so tracking can be
  re-tuned without running the model again.
- `basketvision ball track --detections FILE --out DIR`
  (`tracking/ball_tracker.py`, pure; `tracking/ball_track_run.py`):
  - camera-compensated coordinates (cumulative phase-correlation shift;
    response < 0.2 → shift not applied, frame flagged);
  - greedy association around a constant-velocity prediction, gate 60 px +
    900 px/s × time since the last observation, cost relative to the gate;
  - implausible jumps (> 3000 px/s from the last observation) rejected;
  - a gap longer than one frame and 0.1 s is bridged only between two
    confident (≥ 0.5, D015) observations; tracks end after 0.5 s;
  - gaps ≤ 0.35 s inside a track are linearly interpolated and flagged
    `interpolated` (no confidence); nothing is extrapolated;
  - classes: `noise` (< 3 observations), `static` (p90 camera-compensated
    speed ≤ 200 px/s), `ball`;
  - per-frame ball: observed beats interpolated, then larger summed
    confidence; other `ball` tracks at the frame are counted as competing.
  - Outputs: `ball_tracks.json`, `report.md`, `timeline.png`,
    `ball_tracks.mp4` (orange: ball track, thick when chosen; yellow:
    interpolated; purple: static; grey: noise; trail of the chosen track).

## Verification — 2026-10-13

- `ruff check`: PASS. `pytest`: 158 passed (14 synthetic tracker unit tests:
  moving ball, short/long gap, crossing balls, implausible jump, static FP
  during a pan, carried-but-slow ball, isolated detections, low confidence
  and duplicates, weak bridging in both directions, consecutive weak frames at
  10 fps, a static track not stealing a reappearing ball, unreliable camera
  shift, ordering, config; 1 end-to-end test with a fake detector on a
  synthetic 62 s video).
- Camera motion vs the TASK 011 hoop track (the hoop moves exactly with the
  camera), 1,643 frame pairs: median difference 1.1 px/frame, p95 4.1 px;
  phase-correlation response p01 0.38.
- Detection pass on real `segment_01`: 1,996 frames in 3.9 min on MPS
  (≈102 ms/frame), peak RSS 1.2 GB; ball detections in 1,231 frames.
- Tracking (`artifacts/runs/task_012_ball_track/`): 1.6 min with the overlay
  video.

| Per-frame ball | Seconds | Share |
|---|---:|---:|
| observed | 27.85 | 46% |
| interpolated | 3.50 | 6% |
| missing | 28.63 | 48% |

- Tracks: 43 ball, 35 static, 94 noise; 0.23 s with competing ball tracks;
  3 rejected jumps; 3 frames with an unreliable camera shift.
- Shot windows (release − 1 s to rim/anchor + 1 s): made 17–20 s → observed
  1.60 s, interpolated 0.27 s, missing 1.13 s (one track, followed to the rim);
  missed 41–45 s → observed 2.17 s, interpolated 0.30 s, missing 1.53 s,
  longest gap 1.30 s in flight, five tracks (split at the rim bounce).
- The long misses are detector misses, not tracker losses: 56 frames at
  16.85–18.12 s contain only 4 ball detections (all < 0.34), 39 frames at
  41.58–42.85 s only one (0.39).
- Static tracks: the yellow object on the bench (around x 1850, y 635 at
  33–62 s), floor/wall objects, and the ball held still by the referee at
  49.5–52.9 s (conf 0.50) — motion alone cannot tell a held ball from an
  object, so that time is `missing`.

## Tuning history (same detections, measured, not guessed)

1. Static rule on compensated extent ≥ 1 s: 10.93 s of competing tracks;
   bench/floor FPs chosen as "ball" (checked visually).
2. p90 speed ≤ 200 px/s (FPs ≤ 154, held-then-dribbled ball 373) and weak
   detections not bridging gaps: competing 0.23 s.
3. Integration test exposed two bugs: consecutive frames at 10 fps counted as
   a gap, and absolute-distance cost let a nearby static track take a ball
   reappearing after a gap → consecutive-frame rule, gate-relative cost (the
   new unit test fails on the old cost).
4. Gate-relative cost let a weak static track absorb a distant confident
   ball after its own gap (competing 1.83 s) → bridging requires both ends
   confident: competing 0.23 s.

## Visual check

Scratch contact sheets of the overlay at the made shot (ball to the rim),
the missed shot (rebound off the rim), the bench FP (purple), the held ball,
and the ten longest interpolations (dribbles, ball at the rim, rebound):
plausible. Linear interpolation cuts the corner of a dribble bounce.

## Known limitations

- Detector recall in flight is the bottleneck (no fine-tuning without
  approval); 48% of the segment has no ball.
- A ball held still is classified static.
- Linear interpolation (≤ 0.35 s) ignores bounces and parabolas.
- No zoom model in camera compensation; single pilot segment; thresholds
  tuned on this camera only.

## Status

IMPLEMENTED — awaiting the user's review of
`artifacts/runs/task_012_ball_track/ball_tracks.mp4` and approval.
