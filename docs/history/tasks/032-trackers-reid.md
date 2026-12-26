# TASK 032 — New trackers and ReID

Date: 2026-12-26. Approved by the user after the audit of the public repository.

## Method

Every tracker gets the same input: the v13 detections, camera offsets, number
readings and colour teams of `task_030_run`. The identity rules (D040) and the
checks are also the same; only the association changes. The harness gives the
published result for the current tracker. ReID thresholds are the library
default or the published SportsMOT values, not tuned on this video.

Encoder: `osnet_x1_0_sportsmot`, one embedding for each of the 78,972 boxes.

## Can ReID tell teammates apart?

AUC over pairs of clearly read players (3,764 readings, 10 players), balanced
per pair of identities. 0.5 is chance.

| Time between the two crops | Teammates, ReID | Teammates, colour | Opponents, ReID | Opponents, colour |
|---|---:|---:|---:|---:|
| 0–1 s | 0.954 | 0.923 | 0.993 | 0.999 |
| 1–5 s | 0.852 | 0.727 | 0.972 | 0.998 |
| 5–30 s | 0.691 | 0.564 | 0.935 | 0.996 |
| 30–180 s | 0.695 | 0.532 | 0.925 | 0.993 |

ReID is better between teammates, colour between teams. After about 5 s ReID
alone is too weak to identify a player, so the jersey number stays necessary.
Clear readings mostly show players from one side, which may flatter both.

## Trackers

Correct / wrong / abstained. Teams on 257 crops, numbers on 93 crops, shooters
on 9 shots. "—": not measured.

| Tracker | Tracks | Team | Number | Shooter team | Shooter number |
|---|---:|---|---|---|---|
| Current (D040, colour) | 507 | 229 / 10 / 18 | 50 / 5 / 38 | 7 / 0 / 2 | 4 / 0 / 5 |
| BoT-SORT | 209 | 161 / 9 / 87 | 57 / 4 / 32 | — | — |
| BoT-SORT + ReID, default | 210 | 197 / 9 / 51 | 62 / 4 / 27 | — | — |
| BoT-SORT + ReID, SportsMOT values | 176 | 213 / 12 / 32 | 61 / 6 / 26 | 5 / 0 / 4 | 3 / 0 / 6 |
| BoT-SORT + ReID, adaptive | 183 | 185 / 13 / 59 | 60 / 5 / 28 | — | — |
| Current, ReID instead of colour | 245 | 222 / 27 / 8 | 61 / 6 / 26 | — | — |
| **Current, colour gate + ReID cost (0.3425)** | 494 | 228 / 9 / 20 | **57 / 4 / 32** | 7 / 0 / 2 | 4 / 0 / 5 |

The last row with other ReID thresholds: 0.2 gives numbers 59 / 3 / 31, 0.25 and
0.4 give 57 / 4 / 32; teams stay at 228–229 correct.

BoT-SORT has no team or number gate, so its longer tracks mix players more
often (27–34 tracks with contradicting readings, against 18), and the 90% colour
vote then abstains.

## Limits

One game, and the same crops used to tune D040. Seven more numbers right out of
93 is encouraging, not proof. The shooter result does not change. McByte was not
tested (SAM and Cutie weights, no approval requested).

## Cost

Embeddings: 205 s for the video on MPS, while another job used the GPU.
Tracking: 6.6 s instead of 3.1 s.

## Integration (D045)

The user asked for the pipeline to include this and to show the whole flow on
the only game available. ReID is on by default, and the debug video now also
shows players, numbers, referees and the shooter.

`artifacts/runs/demo_run/` is a pipeline run with stages 01, 02, 03, 06 and 07
copied from `task_030_run` (their code and inputs did not change) and the other
stages run again. The integrated tracker gives the numbers of the experiment:
teams 228 / 9 / 20, numbers 57 / 4 / 32, shooters 7 / 0 / 2 and 4 / 0 / 5. Shots
do not depend on the players and are unchanged: 4 of 4 made shots, no false
positive.

- Stage 04 took 929 s (175 s before) while another job used the GPU. It embeds
  one frame at a time through the public API of `reid`, about 11 ms per box;
  full batches need about 5 ms. The cost on a free GPU was not measured.
- Seen in the video: at 18.1 s the track of the first shooter is on a teammate,
  next to the real number 0; at 18.75 s, in the earlier run, it was on the
  shooter. Some people on the bench get a team colour.

Local files: `artifacts/runs/task_032_reid/` (scripts, results, embeddings).
