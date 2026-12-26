# Task 027 (revised, D038) — Player identity on the whole video

**Status:** COMPLETED — gate passed on 2026-10-14 ("Va bene procedi",
option 1): EasyOCR kept, the reference identities are the D040 tracking
with 3 consecutive checks and a 1 s carry
(`artifacts/runs/task_027_tracked_identities_v2/`); next is TASK 029.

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

The user confirmed on 2026-10-14 ("si confermo"): cluster 1 = Squadra A,
cluster 0 = Squadra B, the list above, A #5 and B #21 as new players when
read consistently. Stored in `data/annotations/player_list.json`
(`annotation/player_list.py`, bound to `enrolment.json` by SHA-256).

## (c) Identities

Test labels (before any identity run): `players sample-identity-crops`
sampled 300 player/referee boxes (≥ 0.5) evenly in 30-175.2 s
(`data/annotations/identity_crop_labels.json`, `annotation/identity_labels.py`:
`team_a#6`, `team_a#?`, `referee`, `other`, `not_evaluable`). Claude drafted
them by eye: 85 with a visible number (A: 0 ×7, 2 ×18, 3 ×17, 5 ×1, 6 ×12,
11 ×9; B: 21 ×1, 22 ×10, 34 ×3, 64 ×7), 126 team with the number hidden,
46 referees, 13 other, 30 not evaluable. Review app
`apps/identity_crops_app.py` (`a6`, `b?`, `r`, `o`, `x`).

`players identify` (`players/identity.py`, `players/identity_assign.py`):

- Team of a fragment: referee by class; else the jersey of its number
  readings when ≥ 3 agree at ≥ 80%; else its colour cluster.
- New numbers: outside the list and not one digit of a listed number,
  voted by ≥ 2 fragments: B #21 added (A #5 not).
- Each fragment is cut where two confirmed numbers (≥ 3 readings each)
  alternate; each part resolves its readings of the team's jersey in the
  closed set (≥ 3 supporting, ≤ 40% against; unresolvable readings count
  against).
- One identity cannot be in two places: of two segments with the same
  identity overlapping > 0.2 s, the less supported loses its number, unless
  their boxes overlap (IoU ≥ 0.3: two fragments on one player). A first run
  without this exception had 110 conflicts, 40 of them two fragments on one
  player.

Run `artifacts/runs/task_027_identities/` (3 min with the video): 700
segments (188 identified, 246 no number, 78 conflict, 163 no team, 25
referee), 54 fragments cut. Tracked observations: identified 41%, no
number 25%, conflict 17%, no team 8%, referee 8%. `identities.mp4` shows
every frame with "team number · fragment" labels.

Annotated shooters, identity present from release − 1 s to release + 0.5 s
(presence in the scene, not attribution): 4 of the 8 test shots (shot 1 is
in the enrolment span). Missing: shot 2 B #34, shot 3 B #4, shot 7 B #22,
shot 9 B #21.

## (c) Measurement

The user reviewed the 300 crops on 2026-10-14 ("ok ho revisionato") and
changed 9 drafts: 8 hidden numbers became visible (A 6, 11, 0; B 34,
22 ×4) and one A #5 became A #6. Final labels: 93 with a
visible number (A 0 ×8, 2 ×18, 3 ×17, 6 ×14, 11 ×10; B 21, 22 ×14, 34 ×4,
64 ×7), 118 team with the number hidden, 46 referees, 13 other, 30 not
evaluable. No labelled number is outside the list (+ B #21).

Run `artifacts/runs/task_027_identities_eval/` (`--no-video`). The first
attempt failed writing the hidden-number breakdown (tuple keys in JSON) and
counted "no team" fragments as "no fragment"; both fixed, with an assertion
in the end-to-end test. Each crop is matched to the fragment point of the
same frame with IoU ≥ 0.5 (all 300 matched).

- Team, 257 crops of a player or referee: correct 209 (81%), wrong 35,
  abstained 13 (no team). By segment status: identified 98 / 4 wrong,
  no number 56 / 3, referee 27 / 0, conflict 28 / 28. Conflict segments
  carry a team no better than chance.
- Number, 93 crops with a visible number: correct 59 (63%), abstained 29,
  wrong 5 (precision of the given numbers 59 / 64 = 92%). Errors: B 34
  → B 4, B 64 → B 4 (one digit read as the smaller number), B 64 → A 6,
  A 6 → B 34 (wrong team), A 2 → B ? (conflict, wrong team).
- Crops whose number is hidden but given one by the fragment: 39; their
  correctness cannot be checked from the crop alone.
- Other / not evaluable crops given a player identity: 33 (bench, staff,
  overlaps).
- Annotated shooters present around the release: 5 of 9 (4 of the 8 test
  shots), unchanged: missing B #34 (shot 2), B #4 (3), B #22 (7), B #21 (9).

All counts come from one 2:55 video and a few hundred crops: anecdotes, not
estimates.

## (d) Number in the tracking loop (D040)

The user judged (c) worse than before (2026-10-14) and asked for layers:
player, then team when possible, then a tracker weighted by motion,
appearance and the jersey number, read only when well visible and re-checked
every x frames so that a different number reveals a switch. Claude's
translation (x = 5 frames, 2 agreeing checks to confirm or switch) was
confirmed ("si confermo, procedi"); details in D040.

- Clear reading: detector ≥ 0.7, OCR ≥ 0.7, number box ≥ 24 px, inside
  exactly one player box, resolved in the team's closed set. On the 200
  reviewed number crops of TASK 028: 61 correct, 0 wrong, 0 false readings
  (in-sample).
- `players identity-features` → `artifacts/runs/task_027_identity_features/`
  (178 s, 4,940 number boxes read, 15 MB JSON + 40 MB histograms).
- `players track-identities` (3.5 s per run) →
  `artifacts/runs/task_027_tracked_identities/` (with `identities.mp4`).

Measured on the same 300 crops and 9 shots:

| | Fragments (c) | Tracking loop, new number from 1 track | Tracking loop (default, 2 tracks) | + carry ≤ 1 s | No carry |
|---|---|---|---|---|---|
| New numbers added | B 21 | A 5, B 21, 72 | none | none | none |
| Team correct / wrong / abstained (257) | 209 / 35 / 13 | 230 / 9 / 18 | 230 / 9 / 18 | 230 / 9 / 18 | 230 / 9 / 18 |
| Number correct / wrong / abstained (93) | 59 / 5 / 29 | 56 / 11 / 26 | 59 / 6 / 28 | 58 / 4 / 31 | 49 / 3 / 41 |
| Hidden-number crops given a number | 39 | 47 | 41 | 27 | 23 |
| Shooter present, test shots (of 8) | 4 | 6 | 6 | 5 | 4 |
| Tracked observations with a number | 41% | 40% | 40% | 28% | 24% |

"Wrong" includes the wrong-team cases. The first run added new numbers from
6 clear readings alone; A #5 and B #72 were misreadings of A #6 and B #22
(4 number errors). The default now needs 2 tracks confirming a new number
(the D038 rule): no number is added, so B #21 (the shooter of shot 9, read
by one track only) is lost. Split by status in the first run: confirmed
47 correct / 4 wrong, carried 8 / 6.

Findings:

- The team is much better: 9 wrong instead of 35, because the number and
  team gates keep tracks from crossing teams.
- No switch was ever detected (0 tracks): the gate refuses a box with a
  different clear number before two checks can disagree, so a swap shows up
  as a track ending and a new one starting, not as a switch inside a track.
- Carrying an identity between checks is where most number errors remain;
  limiting the carry trades errors for coverage (table).
- Shooters still missing in the default: B #4 (shot 3), A #6 (shot 8),
  B #21 (shot 9, not in the list).

The carry limit and the new-player rule were set after seeing these labels;
the comparison is in-sample and an anecdote.

## (e) Comparison with Roboflow's notebook, point 1 (D040 amended)

The user asked to inspect Roboflow's blog post and notebook on identifying
basketball players. Same detector project (their v4, our v13); numbers read
by a fine-tuned SmolVLM (`basketball-jersey-numbers-ocr/3`) on every number
box with no confidence filter, every 5 frames, validated by 3 identical
consecutive readings; numbers matched to SAM2 masks (IoS > 0.9); SAM2
prompted on the first frame only (clips of a few seconds); team by SigLIP +
UMAP + k-means once per track. Our clear readings were checked on the
identity crops: 24 of 35 read number boxes are clear, all 24 correct; the
remaining number errors come from carried identities and a number box of a
player behind (A #2 read as B #34).

Point 1 (approved: "si procedi con il punto 1 e prepara la scheda. Evitiamo
SAM2 per ora"): 3 identical consecutive checks to confirm or switch, carry
≤ 33 frames, and the overlay marks clearly read boxes (thick yellow border,
"read a 6" below) and carried identities (`~`).
Run `artifacts/runs/task_027_tracked_identities_v2/` (with `identities.mp4`):

| | D040 default (2 checks, no carry limit) | Point 1 (3 checks, carry ≤ 1 s) |
|---|---|---|
| Team correct / wrong / abstained (257) | 230 / 9 / 18 | 230 / 9 / 18 |
| Number correct / wrong / abstained (93) | 59 / 6 / 28 | 56 / 5 / 32 |
| Hidden-number crops given a number | 41 | 27 |
| Shooter present, test shots (of 8) | 6 | 4 |
| Tracked observations with a number | 40% | 28% |

Number errors left: A 6 → A 2 (×2), B 64 → A ?, A 6 → B ?, A 2 → B 34.
The reader proposal (Roboflow's fine-tuned SmolVLM) is recorded in
`docs/MODEL_LICENSES.md` as proposed, not approved; nothing downloaded.

## (f) Roboflow's jersey VLM (D041)

Downloaded after the user's approval (disk freed first: `uv cache prune`,
and the user ran `docker image prune -a`). `configs/number_reading_vlm.yaml`
→ `artifacts/runs/task_028_number_reading_vlm/` (200 crops in 272 s on MPS).
At the D040 clear point EasyOCR reads 61 correct / 0 wrong / 0 false, the
VLM 57 / 5 / 2; it is worse at every operating point and ~135× slower
(table in D041). Not adopted.

## Tests

353 pass: identity tracker unit tests (clear readings, checks, switches, carry, gates, re-link, take-away), identity unit tests (Hellinger, k-means, ambiguity, proposal per
jersey, team of a fragment, new numbers, cuts, conflicts), apps
(`test_identity_crops_app.py`), and probe → whole-video track → enrol →
identity crops → identify end to end (fake detector and reader).
