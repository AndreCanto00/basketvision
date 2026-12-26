# TASK 011 — Hoop position propagation and verification

## Authorization and scope

Approved by the user on 2026-10-13 (no preference between OpenCV and NumPy;
OpenCV chosen for speed, D017). Goal: follow the hoop between the TASK 010
keyframes, including inside intervals and during camera pans, and mark frames
`unknown` (no box) wherever the position is not reliable. Ball tracking is
TASK 012.

## Implementation

- `configs/hoop_tracking.yaml`: content ROI, half-resolution matching, 48 px
  template context, 160 px search radius and max step, `min_score` 0.6,
  `min_anchor_score` 0.5, running-template update (≥0.9, rate 0.1), lost after
  5 failures, whole-picture reacquisition ≥0.85, conflict at 24 px.
- `tracking/hoop_propagation.py` (pure, works on in-memory frames):
  - every visible keyframe in the segment is an anchor; NCC passes run
    forwards and backwards with constant-velocity prediction until the next
    keyframe, a manual `not_visible` interval or the segment boundary;
  - acceptance needs the running-template score, the keyframe-template score
    at the same spot (drift guard) and a plausible step;
  - failure reasons: `low_score`, `drift`, `implausible_jump`, `out_of_view`,
    `lost`, `conflict` (forward/backward disagree), `no_anchor`;
  - box size stays the keyframe size; the side is the anchor's.
- `tracking/hoop_track_run.py`: decodes every native segment frame once,
  propagates, runs a leave-one-out keyframe check, writes `hoop_track.json`
  (contract in `docs/DATA_CONTRACTS.md`), `report.md`, `timeline.png` and the
  overlay `hoop_track.mp4` (white: manual box; cyan: propagated; thick green:
  keyframe; red text: unknown with reason; trail of the last 20 centres).
- CLI: `basketvision hoop track --segment ID --out DIR [--config] [--no-video]`;
  refuses to overwrite; outputs staged and moved into place atomically.
- Reinitialization: add or correct a keyframe in `apps/hoop_roi_app.py` and
  rerun `hoop track`; within a run, a lost pass reacquires automatically.
  The tracker never edits `hoop_rois.json`.

## Verification — 2026-10-13

- `ruff check`: PASS. `pytest`: 143 passed (9 synthetic propagation unit
  tests: pan, occlusion → unknown → lost → reacquired, reacquisition off,
  not-visible blocking, conflicting keyframes, hoop leaving the picture,
  excluded anchor, config validity; 2 CLI integration tests on a synthetic
  62 s panning video).
- Real `segment_01` (4–64 s, 1,996 native frames, 20 user-approved keyframes),
  output `artifacts/runs/task_011_hoop_track/`; ≈3 min on this Mac including
  the 18 leave-one-out reruns and the overlay video; peak RSS ≈0.98 GB. Two
  runs gave identical per-frame output.

| | Manual intervals (TASK 010) | After propagation |
|---|---:|---:|
| Hoop box | 43.09 s | 49.82 s |
| Not visible | 8.50 s | 8.50 s |
| Unknown | 8.41 s | 1.67 s |

- 6.77 s newly boxed where the manual ROIs were unknown (pans); 0.00 s of
  manual visible time lost.
- Remaining unknown: 6.18–6.52 s and 23.32–23.52 s (hoop leaving the picture
  during a pan, before the manual not-visible intervals), 12.02–12.38 s,
  14.78–15.52 s and one frame at 15.62 s (fast pan/zoom); reasons
  `low_score` 26 frames, `lost` 24 frames. One reacquisition (14.75 s),
  visually correct.
- Propagated scores: running template median 0.998 (min 0.601); keyframe
  template median 0.965 (p05 0.808).
- Inside the manual intervals the tracked box is up to 24 px (median 2 px)
  away from the constant manual box: the camera motion TASK 010 could not
  follow.
- Leave-one-out: 16/18 hidden keyframes re-propagated from neighbours, centre
  error median 2.0 px, max 4.5 px; hoop_0001 has no other anchor before the
  not-visible interval, hoop_0005 fell in a low-score stretch. The keyframes
  are Claude's draft accepted by the user (made with the same kind of
  matching), so this is agreement, not independent accuracy.
- Visual check (scratch contact sheets, 17 frames chosen in the formerly
  unknown pans, at the reacquisition and at the 24 px max offset): every
  propagated box is on the rim, including motion-blurred frames; the frame at
  23.32 s with the hoop leaving the picture is correctly unknown.

## Known limitations

- No scale estimation: a zoom shows up as `unknown`, not as a resized box.
- Reacquisition searches the whole picture; with two similar hoops it could
  in principle latch onto the other one (not observed here).
- Single 60 s pilot segment; thresholds are set on this camera only.
- `opencv-python-headless` bundles GPL codec libraries (redistribution note
  in `docs/DEPENDENCY_LICENSES.md`).

## User review — 2026-10-13

The user noted that the cyan trail can get very long and the box is followed
up to the picture edge (screenshot at 23.283 s, score 0.69, keyframe-score
0.58). Checked by eye: the box is on the rim, which is half cut by the right
edge; the trail is long because the camera pans ≈30 px per frame. Options
measured on `hoop_track.json`:

- trail/speed threshold (>450 px over 20 frames): −0.33 s, but also removes
  the verified-correct pan at 13.9–14.0 s;
- edge margin 96 px on the sides + `min_score` 0.75: −≈0.55 s (6.1–6.2,
  15.5–15.7, 23.2–23.3, 26.5–26.8 s), exactly the leaving/uncertain frames;
- shorter drawn trail (display only).

The user chose to keep the current behaviour for now and proceed. The edge
margin is the first candidate if partial hoops at the picture edge cause
problems in TASK 013.

## Status

COMPLETED — approved by the user on 2026-10-13 ("lasciamo così e
proseguiamo").
