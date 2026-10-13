# TASK 013 — Candidate shot windows

## Authorization and scope

Approved by the user on 2026-10-13 ("Sì procedi, sono soddisfatto del task
12"). Recall-oriented time windows around the rim from ball–hoop geometry and
ball motion; no made/missed classification (TASK 014). Evaluated against the
two annotated shots of the pilot segment; counts are examples, not rates.

## Implementation (D019)

- `configs/shot_candidates.yaml`: rim reference point (25% down the hoop
  box), trigger radii in rim widths, look-back, missing-stretch length,
  merge gap, padding, uncertainty fractions, ground-truth tolerance.
- `events/shot_candidates.py` (pure):
  - per frame with hoop box (TASK 011) and ball box (TASK 012): ball offset
    from the rim in rim widths (zoom-independent), above/below the rim;
  - triggers: `near_rim` (≤ 3 w), `approach_from_above` (above the rim,
    ≤ 6 w, ≥ 0.3 w closer than 0.2 s earlier), `lost_near_rim` /
    `found_near_rim` (ball box within 3 w at either end of a ≥ 0.2 s missing
    stretch);
  - triggered frames < 1 s apart form one window (de-duplication), padded
    1.5 s before/after and clipped to the segment; where two padded windows
    would overlap, the boundary is set halfway between their trigger groups
    (windows never overlap);
  - evidence per window: trigger counts, closest approach and its time, ball
    above/below-rim seconds, ball and hoop status seconds, hoop side, ball
    tracks; `uncertain` when > 50% of the window has no ball box or no known
    hoop;
  - ground-truth coverage: a window covers an event when it overlaps
    [release, rim crossing or anchor] ± 1 s.
- `events/shot_candidates_run.py` and
  `basketvision shots candidates --hoop-track … --ball-tracks … --out DIR`:
  joins the two tracks frame by frame (same video and segment, refused
  otherwise), writes `candidates.json`, `report.md`, `timeline.png` and one
  review clip per candidate (`clips/cand_NNNN.mp4`: hoop box green, ball
  orange/yellow, distance and triggers per frame).

## Verification — 2026-10-13

- `ruff check`: PASS. `pytest`: 171 passed (11 synthetic unit tests: rim
  offset units, shot from above, hovering without approach, ball lost by the
  rim, short gap not triggering, unknown hoop, merge/split without overlap,
  uncertainty flag, ordering, ground-truth tolerance, config; 2 CLI tests on
  a synthetic 62 s video including the clip and mismatched inputs).
- Real `segment_01` (`artifacts/runs/task_013_shot_candidates/`, 1,996
  frames, seconds):

| Candidate | Window (s) | Closest approach | Ball above / below rim | Uncertain | Annotated shot |
|---|---|---|---|---|---|
| cand_0001 | 17.15–20.63 | 0.11 w at 19.52 | 0.90 / 1.17 | no | event_0001 made |
| cand_0002 | 20.63–23.08 | 2.82 w at 21.55 | 0.00 / 1.22 | ball missing | – |
| cand_0003 | 34.92–38.35 | 1.96 w at 36.58 | 0.00 / 1.50 | ball missing | – |
| cand_0004 | 41.58–47.67 | 0.51 w at 44.15 | 1.77 / 1.60 | no | event_0002 missed |
| cand_0005 | 47.67–50.53 | 2.37 w at 49.03 | 0.00 / 0.17 | ball missing | – |

- Both annotated shots covered (2/2), each by one candidate; 3 extra
  candidates; 18.3 s of 60 s inside windows; 35.1 s with no measurable
  ball–rim distance (ball or hoop missing), where no candidate can start.
- Visual review of the extra clips: cand_0002 is the inbound under the right
  hoop after the made basket; cand_0005 a stoppage with the ball at the
  referee; cand_0003 play in the paint with the ball 2 widths below the rim
  (no shot annotated there — for the user to confirm). All three have the
  ball only below the rim (in the image), the two real shots both above and
  below: a candidate feature for TASK 014, not used to filter here.
- First version merged overlapping padded windows (3 candidates, one 9 s
  long mixing the missed shot with the following stoppage); replaced by the
  halfway split so distinct trigger groups remain distinct.

## Known limitations

- 2D image geometry: "near the rim" can be a ball far in front of or behind
  it (inbounds, players under the basket).
- A shot whose flight and rim contact are both unseen by the detector cannot
  produce a candidate (the missed shot is caught only near the rim, 43–45 s).
- Annotated times are whole seconds; matching uses ± 1 s.
- Single pilot segment with two annotated shots.

## User review — 2026-10-13

The user confirmed that only cand_0001 and cand_0004 are real shots;
cand_0002, cand_0003 and cand_0005 are not shot attempts (cand_0003 included).
On `segment_01`: 2 of 2 annotated shots covered, 3 of 5 candidates are false
triggers — all three with the ball never above the rim in the image.

## Status

IMPLEMENTED — candidates reviewed by the user (above); TASK 014 must reject
the three false triggers with explicit rules.
