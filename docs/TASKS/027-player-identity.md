# Task 027 (revised, D038) — Player identity on the whole video

**Status:** IN PROGRESS — part (b): the player list proposal waits for the
user's confirmation.

## Authorization

The user approved TASK 028 with D039 and the revised TASK 027 on
2026-10-14 ("Si procediamo"). Plan: (a) detection on every frame,
fragments, teams; (b) number readings and the player list from 0-30 s,
confirmed by the user; (c) identity (closed set, cut, stitch), new test
labels on 30-175 s reviewed by the user, measurement. No new model or
download.

## (a) Detections, fragments, teams

- `player_probe.yaml` gained `sampling.all_frames`; `configs/player_detections.yaml`
  runs v13 on all 5,910 frames (`artifacts/runs/task_027_detections/`,
  59.7 ms/frame on MPS, 372 s, 23 MB JSON).
- `players track --whole-video` treats every frame as one window
  `whole_video` (`artifacts/runs/task_027_fragments/`, appearance tracker
  unchanged, 127 s): 509 fragments (484 player, 25 referee by class
  majority), duration p50 1.5 s, p90 12.2 s; 58,864 of 59,077 confident
  boxes in a fragment. Crop-label check (TASK 025, 282 of 300 crops on a
  fragment): 5 fragments hold both teams (31, 158, 292, 304, 378).
- `players enrol` (`players/identity.py`, `players/identity_run.py`,
  `configs/player_identity.yaml`, 3 min): per fragment the mean torso HSV
  histogram and the readings of the number boxes inside its boxes
  (detector ≥ 0.7, EasyOCR `gray_or_inverted`, D039): 8,105 readings.
- Teams: referees by detector class majority (25 fragments); the other
  fragments of 0-30 s (≥ 15 points) clustered by K-means k = 2 on
  Hellinger vectors: cluster 0 torso V/S 87/149 (navy; its number boxes
  1,970 dark / 508 light), cluster 1 148/59 (white; 152 / 5,219). 208 of
  509 fragments are too ambiguous for a team (nearest / second nearest
  > 0.8), mostly short ones.

## Changes during the task

- A first k = 3 clustering did not isolate the referees (they joined the
  navy cluster) and gave a small odd bright cluster: replaced by referees
  by class + k = 2.
- Numbers counted per fragment cluster mixed teams (white numbers in
  navy fragments, from overlapping players). Each reading now carries the
  jersey of its own number box.
- The jersey of a number box was its median brightness (D039); a big red
  "0" fills its box and read as dark. The jersey is now the brightness of
  a ring of jersey around the box (margin 0.3, dark ≤ 64): on the 125
  labelled numbers navy max 56, white min 72 (the box rule overlapped).
  TASK 028 re-measured with it (`task_028_number_reading_v3`): unchanged
  single readings (68 / 0), vote 50 / 1 (was 50 / 2); the oracle navy set
  no longer contains 0.

## (b) Player list proposal (0-30 s)

`artifacts/runs/task_027_enrolment/` (`report.md`, `numbers.jpg`
evidence, `clusters.jpg`). Numbers read on each jersey in 0-30 s
(fragments voting it / readings):

- Light (white): 6 (6 / 169), 0 (4 / 252), 2 (3 / 325), 3 (3 / 35),
  1 (1 / 37; the crops show 11).
- Dark (navy): 00 (3 / 49), 4 (1 / 52), 64 (1 / 52), 22 (1 / 37),
  0 (1 / 35; the crops show 00), 6 (0 / 33; the crops show 4), 34 (0 / 19),
  3 (0 / 8; the crops show 34).

Claude's proposal after looking at `numbers.jpg`: Squadra A (white,
cluster 1) 0, 2, 3, 6, 11; Squadra B (navy, cluster 0) 00, 4, 22, 34, 64.
Numbers labelled or annotated later in the video but not seen in 0-30 s:
A #5 (one crop), B #21 (shooter of shot 9).
