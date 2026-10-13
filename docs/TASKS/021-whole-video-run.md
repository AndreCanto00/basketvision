# Task 021 — Whole-video run (0–175 s, both detectors)

## Authorization

Plan approved by the user on 2026-10-13 ("Approvo", D030). The user approved
the hoop track over the whole video ("il canestro è ben tracciato"),
annotated 9 shots over 0–175 s and marked `segment_01` complete.

## Inputs

- `data/raw/game.mp4` (175.18 s, 5,910 frames); `segment_01` = 0.0–175.18 s.
- Hoop: 40 keyframes (`hoop_0021`–`hoop_0040` drafted in 020B and approved
  by the user, recorded in their notes).
- Ground truth: 9 annotated shots, 4 made / 5 missed, all `evaluable`;
  timestamps at whole seconds (resolution ≈ ±0.5 s).
- Detectors: basketball RF-DETR v13 (default, D030) and RF-DETR Medium COCO
  (comparison), unchanged configurations and thresholds.

## Runs

| Stage | Basketball v13 | COCO |
|---|---|---|
| Hoop track (shared) | `artifacts/runs/task_021_hoop_track` | same |
| Detection | `task_021_bb_detect` | `task_021_coco_detect` |
| Ball tracking | `task_021_bb_ball_track` (with video) | `task_021_coco_ball_track` |
| Candidates | `task_021_bb_candidates` (with clips) | `task_021_coco_candidates` |
| Rules | `task_021_bb_shots` (with clips) | `task_021_coco_shots` |
| Events + evaluation | `task_021_bb_events` | `task_021_coco_events` |
| Exports | `artifacts/exports/task_021_clips`, `task_021_montage`, `task_021_debug` | — |

Both detection files cover the same 5,910 frames (decode indices aligned).
Hoop track: box on 142.3 s, unknown 24.4 s (camera at mid-court), not
visible 8.5 s — the same result the user approved in 020B.

## Results

**Made shots (tolerance 3 s, 1:1 Hungarian matching):**

| Detector | TP | FP | FN | Precision | Recall | Median abs. time error |
|---|---:|---:|---:|---|---|---:|
| Basketball v13 | 4 | 0 | 0 | 1.000 | 1.000 | 0.36 s |
| COCO | 3 | 0 | 1 | 1.000 | 0.750 | 0.35 s |

**Every annotated shot, basketball v13:**

| Annotation | Label | Prediction | Status | Reason (rules) |
|---|---|---|---|---|
| event_0001 (19 s) | made | ev_0001 19.50 s | made | crossed through rim, exit through net |
| event_0002 (44 s) | missed | ev_0002 44.15 s | missed | bounced up, crossed outside rim |
| event_0003 (68 s) | missed | ev_0003 68.54 s | **uncertain** | crossed through rim box but exit outside net (contradiction) |
| event_0004 (77 s) | missed | ev_0004 77.75 s | **uncertain** | ball lost at the rim |
| event_0005 (88 s) | made | ev_0005 88.34 s | made | crossed through rim, exit through net |
| event_0006 (112 s) | missed | ev_0006 112.32 s | missed | crossed outside rim |
| event_0007 (122 s) | missed | ev_0007 122.72 s | missed | crossed outside rim |
| event_0008 (144 s) | made | ev_0008 144.37 s | made | crossed through rim, exit through net |
| event_0009 (163 s) | made | ev_0009 163.02 s | made | crossed through rim, exit through net |

- No shot missed, no made shot confused with a missed one, no event without
  an annotated shot. 12 candidates, 3 rejected as `not_a_shot` (never above
  the rim).
- COCO differs only on event_0008 (made → `uncertain`, ball lost at the rim)
  and has 14 candidates (5 rejected).

**Detector proxies (label-free, whole video):**

| | Basketball v13 | COCO |
|---|---:|---:|
| Frames with ball ≥ 0.3 | 59.7% | 56.7% |
| Frames with ball ≥ 0.5 | 48.1% | 39.2% |
| Static false-positive tracks | 47 | 64 |
| Mean latency (MPS) | 67 ms/frame | 123 ms/frame |

Inside the 9 shot windows (release − 0.5 s to anchor + 1 s) the basketball
model has the ball at ≥ 0.3 in more frames in 7 of 9 shots and a shorter
longest gap in 7 of 9 (worst: event_0002, 1.07 s vs 0.67 s).

## Exports (basketball v13)

- `artifacts/exports/task_021_clips/made/` — 4 clips (5 s before, 2 s after).
- `artifacts/exports/task_021_clips/review/` — 2 `uncertain` clips (68.5 s,
  77.8 s).
- `artifacts/exports/task_021_clips/debug_missed/` — 3 missed shots.
- `artifacts/exports/task_021_montage/highlights.mp4` — 4 made shots, 28.0 s.
- `artifacts/exports/task_021_debug/debug_segment_01.mp4` — 5,910 frames with
  hoop, ball and decisions.

## Issues found and fixed

- **Fusion rounding** (commit `ec88506`): the evidence interval was rounded
  to 3 decimals after selecting frames with 6-decimal times; one frame fell
  just outside and the schema rejected the event. Bounds are now rounded
  first (`evidence_interval`, regression test added). The run resumed from
  fusion; earlier stages were not recomputed.
- **Annotation player** (commit `3fdfaea`): the 162 MB whole-video clip
  stalled the Streamlit page; the player now uses a light copy with
  identical timestamps.

## Deviations from the spec (D031)

- **No chunking.** The spec asks for chunked processing with overlap and
  cross-chunk de-duplication. The source is 2:55 and runs as one segment:
  frames are decoded as a stream and there are no chunk boundaries to de-duplicate. The fusion step already merges
  duplicates across segments (TASK 015) if longer games are split later.
- **Checkpoint/resume is per stage.** Each stage writes its own output
  directory, refuses to overwrite it and verifies its inputs by SHA-256, so a
  failed run restarts from the last completed stage (as after the fusion
  bug). There is no resume inside a stage.
- **Hoop leave-one-out is slow** on the whole video (the hoop stage took
  ≈ 27 min, mostly 38 full re-propagations). It could propagate only between neighbouring keyframes;
  not changed now.

## Limits

- 9 shots, 4 made, one video, one camera: the numbers are anecdotal, not an
  estimate of accuracy on other games.
- The rule thresholds were set on the first 2 shots (TASK 014); the other 7
  shots are the first independent check.
- The hoop depends on manual keyframes (40 for 2:55).
- Release time, team, player and points stay null.

## For the user

1. Watch `highlights.mp4` and the clips in `made/` and `review/`.
2. Optionally confirm or correct the two `uncertain` events (saved
   separately in `reviewed_events.json`):
   `BASKETVISION_EVENTS_PATH=artifacts/runs/task_021_bb_events/events.json uv run streamlit run apps/review_app.py`.
3. Approve TASK 021; next is TASK 022 (packaging and handoff) or the scope
   extension for teams and players (D027).
