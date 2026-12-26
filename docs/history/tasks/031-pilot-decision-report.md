# TASK 031 — Whole-video run, report and gate (teams/players extension)

Date: 2026-10-15. Authorized by the user after approving TASK 030 ("ok
procedi"). This is a decision report, **not a product promise**. It ends at
a mandatory human gate: one direction is proposed and nothing beyond it
starts without approval. No new model, download or fine-tuning.

## 1. Scope of the evidence

| Item | Value |
|---|---|
| Source | `data/raw/game.mp4`, 175.18 s, 2204×1484 screen recording, ≈ 33 fps VFR, 5,910 frames |
| Shots | 9 annotated (4 made, 5 missed); shooter team and number reviewed for all 9 (ground truth 1.1) |
| Player list | built from 0–30 s and confirmed by the user (TASK 027): A 0, 2, 3, 6, 11 / B 00, 4, 22, 34, 64 |
| Crops | 300 identity crops of 30–175 s (team + number), reviewed by the user; 200 number crops (TASK 028); 300 team crops (TASK 025) |
| Run | `artifacts/runs/task_030_run/` — `basketvision run --enrolment artifacts/runs/task_027_enrolment --player-list data/annotations/player_list.json`, code of commit `06448da` (the code of this task differs only in one report sentence) |
| Crop check of that run | `artifacts/runs/task_031_identity_check/` — `players track-identities` on the run's `04_identity_features` with the identity crops (8 s) |

**All results are in-sample anecdotes.** The thresholds of D040 (identity
tracking) were tuned while looking at the 300 identity crops, and those of
D042 (shooter) while looking at the 9 shots. One game, one camera, two
jersey colours.

## 2. Results

### Events (unchanged from TASK 021)

9 events: made TP 4 / FP 0 / FN 0; the 5 missed shots are found (3 missed,
2 uncertain). The detector pass is now shared with the player stages (D043)
and the events are identical.

### Teams and numbers on the 300 identity crops

| Measure | Crops | Correct | Wrong | Abstained |
|---|---:|---:|---:|---:|
| Team (team or referee labelled) | 257 | 229 (89%) | 10 (4%) | 18 (7%) |
| Number (number visible in the crop) | 93 | 50 (54%) | 5 (3 wrong number, 2 wrong team) | 38 (41%) |

- The 10 team errors: 5 referees given a team (56.8, 84.6, 117.2, 121.0,
  122.8 s) and 5 A↔B swaps (50.6, 51.3, 91.0, 121.9, 143.2 s).
- The 3 wrong numbers: team_a#6 read as team_a#2 twice (37.5, 39.5 s);
  team_b#64 given team_a#6 (51.3 s, carried identity).
- 35 crops of non-players or not evaluable people (bench, staff, public,
  occluded) receive a team; 23 crops whose number is hidden are given one
  (not checkable).
- Number `21` of team B is not in the player list (the player did not
  appear in 0–30 s), so it can never be attributed.

Identical to the TASK 029 measurement: the full run reproduces it.

### Shooter of the 9 annotated shots

| Measure | Correct | Wrong | Null |
|---|---:|---:|---:|
| Team | 7 | 0 | 2 |
| Number | 4 | 0 | 5 |

Made baskets per shooter team: predicted team_a 1, team_b 1, unknown 2;
annotated team_a 2, team_b 2. **No wrong attribution**; every gap is a null.

## 3. Good and bad examples

| Example | Time (s) | What to look at |
|---|---|---|
| Good: shooter team_a#0 found in a crowd by the shot class (tie-break) | 18.8 | `08_shooters/shooters.jpg`, `05_player_identities/identities.mp4` |
| Good: team_a#2 holds the ball 25 frames before the ascent, number from the track | 110.5 | same files |
| Good: team_b#22 from a track identity read earlier on the same track | 121.0 | same files |
| Good: free throws, every number read at once (yellow boxes) | 55–57 | `identities.mp4` |
| Bad (null): scrum under the basket, two holders 10 vs 9 frames (team_b#4 shoots) | 86.5 | `shooters.jpg`, debug video |
| Bad (null): same, 9 vs 8 frames (team_a#6 shoots) | 141.5 | same |
| Bad (number null, team right): #34, #4 never read near their shots | 41.6, 67.4 | `identities.mp4` |
| Bad (number null): #21 not in the player list | 160.1 | `report.md` of `05_player_identities` |
| Bad: #6 read as #2 | 37.5, 39.5 | identity crops `idc_0017`, `idc_0021` |
| Bad: referee given a team | 56.8, 117–123 | identity crops `idc_0058`, `idc_0179`, `idc_0190`, `idc_0195` |

## 4. Cost (Apple M4 Pro, 24 GB, MPS)

| Stage of `task_030_run` | Seconds |
|---|---:|
| 01 hoop track (with leave-one-out) | 1,609 |
| 02 detection (v13, every frame, all classes) | 454 |
| 03 ball track (with video) | 145 |
| 04 identity features (colour + EasyOCR on number boxes) | 175 |
| 05 player identities (with overlay video) | 194 |
| 06 candidates / 07 shots / 08 shooters | 86 / 88 / 66 |
| 09 events / 10 evaluation | < 1 |
| 11 clips / 12 montage / 13 debug video | 21 / 10 / 102 |
| **Total** | **≈ 2,950 (≈ 50 min for 2:55 of video)** |

The player stages add ≈ 7 min (≈ 14%). The hoop leave-one-out check is
55% of the time. Peak memory was not measured. Disk: 328 MB per run with
videos.

Human cost (not timed): player list confirmation, 9 shooter labels, 800
crop labels (300 team, 200 number, 300 identity; the last two needed only
for measuring, not for running). For a new game, running needs only the
roster's jersey colours, a player list and hoop keyframes.

## 5. Licenses and assets

No asset added since TASK 027. Used by the extension: RF-DETR basketball v13
(Roboflow Universe, CC BY 4.0 dataset + platform terms, D029/D030), EasyOCR
1.7.2 code Apache-2.0 and `english_g2` weights (D038, `docs/MODEL_LICENSES.md`).
The SmolVLM reader (D041) is measured but not used; its cache (≈ 520 MB in
`models/cache/roboflow/shared-blobs`) can be deleted.

## 6. Backlog

| | Option | Expected benefit | Prerequisite | Effort (estimate) | Main risk | Measurable today? |
|---|---|---|---|---|---|---|
| A | **Second game, out of sample** | first honest measure of team / number / shooter; shows whether D040/D042 thresholds generalize | a second video with the same kind of camera; the user's roster (numbers + colours); shot and shooter labels | user ≈ 1–2 h (hoop keyframes review, shots, shooters, player list check); Claude: drafts, run, report | another camera or jersey colours closer than A/B here | yes, after labels |
| B | Player list from the roster | removes "not in the list" nulls (#21) and the 0–30 s enrolment window | roster with numbers per team | low (hours) | a wrong roster forces wrong numbers (closed set) | partly (1 shot) |
| C | Scrum disambiguation (pose / hand–ball contact) | the 2 team nulls at the basket | a pose model, to be proposed with licenses | medium (1–2 days) | small players, occlusion; fitted to 2 shots | no |
| D | Referee filter | 5 of 10 team errors are referees | none (v13 `referee` class + colour) | low | removing a real player | yes (crops) |
| E | Faster hoop check (no full re-propagation per keyframe) | −20 min per run | none | low–medium | changing a validated stage | yes (same output) |
| F | Fine-tune number reader or detector | more numbers read | labelled data, explicit approval | high | over-fitting one game | no |
| G | Points 2/3 (court keypoints) | score, not only made counts | a court model, licenses | high | outside this extension | no |

## 7. Recommendation (requires approval)

**Direction A — a second game, out of sample**, with B as its first step
(the player list for the new game comes from the roster the user provides,
not from the first 30 s).

Why: every number above is in-sample; the thresholds were tuned on this
game's 300 crops and 9 shots. A, C, D or F cannot be told apart from noise
until there is a game the rules have never seen. B is cheap and needed by A
anyway. D and E are small and can be folded in if the user wants, but they
do not change what we know.

Steps, each with its own STOP:

1. The user supplies the second video and its roster (team colours, numbers).
2. Claude inspects the video, drafts segment and hoop keyframes; the user
   corrects them.
3. The user annotates shots and shooters (no crop labels needed to run).
4. Claude runs `basketvision run` with the player stages **unchanged**
   (thresholds frozen) and reports team / number / shooter against the labels.
5. Next gate: decide between C, D, F with the out-of-sample errors.

If no second game is available, the fallback is B + D on this video, said to
be in-sample.

## 8. Risks

- A second game with a different camera or similar jersey colours may break
  the colour team assignment (D040) before any number is read.
- Numbers are read only when clear (≥ 24 px); a wider shot may leave most
  shooters with a null number.
- The shooter rule depends on seeing the ball's ascent; when the ball is not
  detected, the shooter is null.
- With one more game the metrics are still anecdotes, only less biased.

## Changes in this task

- `events fuse` report: the header no longer says "team and player are null
  by design" when the events carry shooters (schema 1.1); covered by the
  pipeline test. The `task_030_run` report keeps the old sentence (the run
  is not regenerated, so its `events.json` SHA-256 and reviews stay valid).
- `artifacts/runs/task_031_identity_check/`: crop check of the full run.

363 tests pass; ruff clean.

## Gate

Decision requested from the user: approve direction **A** (with B), the
fallback B + D, or another option from §6. Nothing beyond this report starts
before that.
