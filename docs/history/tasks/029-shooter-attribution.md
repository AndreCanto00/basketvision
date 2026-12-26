# Task 029 — Shooter attribution

**Status:** STOP — completed, waiting for the user's review.

## Authorization

The user closed TASK 027 and asked to proceed (2026-10-14, "Va bene
procedi", option 1: EasyOCR kept, move on to TASK 029). No new model or
download.

## Inputs (no new detection run)

- Shots: `artifacts/runs/task_021_bb_shots/shots.json` (9 candidates matched
  to the 9 annotated shots, `first_above_rim_sec` for each).
- Ball: `artifacts/runs/task_021_bb_ball_track/ball_tracks.json` (observed
  ball per frame).
- Players: `players track-identities` now also writes `tracked_points.json`
  (per track: its points with box, detector class, team, number and status,
  and its identity spans). Run `artifacts/runs/task_029_identities/`.

## Two fixes to the D040 identity tracking (found here)

1. A tentative track (never confirmed, then dropped) could read numbers and
   take an identity away from a real track. Only confirmed tracks read now.
2. An identity taken away by another track was treated as lost for the
   whole past; spans now record when they close (`closed`, `closed_sec`) and
   an identity is carried until then.

Effect on the TASK 027 crop measurement (same 300 crops): team 229 / 10
wrong / 18 abstained (was 230 / 9 / 18); number 50 correct / 5 wrong / 38
abstained (was 56 / 5 / 32). Fewer numbers, as many errors. Unit tests for
both cases.

## Method (`players attribute-shooters`, `players/shooter.py`)

1. **Ascent:** in the 2.5 s before the first frame above the rim, the apex
   is the highest observed ball; walking back while the ball keeps rising
   (3 px tolerance) gives the ascent start.
2. **Holding:** from 0.2 s before the ascent start to the first frame above
   the rim, each player track scores one per observed frame where the ball
   centre is within 0.1 box heights of the upper 60% of its box.
3. **Decision:** the top holder wins with ≥ 1.5× the frames of the next;
   else the only close candidate with a detector shot class
   (`player-jump-shot`, `player-layup-dunk`, `player-in-possession`) from
   0.5 s before the ascent wins; else `null`.
4. Team and number from the track's identity at its last holding frame, or
   its nearest identity span within 3 s that it still followed then.

A first rule (last frame with a player near the ball) gave team 6 correct /
2 wrong / 1 null: after the release the ball passes near defenders' raised
hands. All thresholds were chosen after printing the 9 windows: the result
below is in-sample, an anecdote.

## Result (`artifacts/runs/task_029_shooters/`)

| Event | Annotated | Attributed | Reason | Explanation |
|---|---|---|---|---|
| 1 | A #0 | A #0 | shot-class tie-break | three boxes on the ball for one frame; only A #0's track was `in-possession` |
| 2 | B #34 | B ? | most holding frames (13) | team right; the track never read a clear number |
| 3 | B #4 | B ? | most holding frames (9 vs 5) | team right; no clear number on the track |
| 4 | A #0 | A #0 | shot-class tie-break | 10 vs 9 frames (a box with no team); only A #0 had `jump-shot` |
| 5 | B #4 | null | ambiguous | crowd under the basket: A 10 frames, B 9, both with shot classes |
| 6 | A #2 | A #2 | most holding frames (25) | — |
| 7 | B #22 | B #22 | most holding frames (22) | number from the track's span |
| 8 | A #6 | null | ambiguous | A 9 frames, B #64 (defender) 8, both with shot classes |
| 9 | B #21 | B ? | most holding frames (8) | B #21 is not in the list |

Team: 7 correct, 0 wrong, 2 null. Number: 4 correct, 0 wrong, 5 null.
`shooters.jpg` shows the last holding frame of each shot (green chosen,
orange other holders with their holding frames).

## Tests

360 pass: shooter unit tests (ball distance, ascent, decision paths, track
identity with switches and takes), identity tracker tests for the two fixes,
`tracked_points.json` in the end-to-end test.
