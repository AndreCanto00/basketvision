# Task 030 — Fusion, review and outputs

**Status:** STOP — completed, waiting for the user's review.

## Authorization

The user approved TASK 029's shooter rule and the move to TASK 030 on
2026-10-14 ("Si sono convinto"). No new model or download.

## What changed

- **Detector classes (D043):** the v13 entry keeps also
  `player-in-possession`, `player-layup-dunk`, `player-shot-block`,
  `referee` and `number`, so `02_ball_detect` feeds the player stages (no
  second detector pass). Ball tracking filters `ball`: the events of the
  full run equal those of TASK 021.
- **Pipeline:** `basketvision run --enrolment DIR --player-list FILE` adds
  `04_identity_features`, `05_player_identities` and `08_shooters`; stages
  are renumbered (`06_candidates`, `07_shots`, `09_events`, `10_evaluation`,
  `11_clips`, `12_montage`, `13_debug`). Both player inputs or neither;
  without them `events.json` stays 1.0. Older run directories are not
  resumed (other names).
- **Fusion:** `events fuse --shooters shooters.json` writes `events.json`
  1.1: each event gets the shooter of its candidate (track, team, number,
  one evidence frame, provenance; null when the attribution is null);
  `team_id` / `player_id` mirror it. `shooters.json` must come from the
  fused `shots.json` (SHA-256). The report has a shooter column and the
  made baskets per shooter team (counts, not points).
- **Review:** `reviewed_events.json` 1.1 adds `shooter_reviewed`,
  `shooter_team_id`, `shooter_number`; the app shows the predicted shooter,
  lets the reviewer correct team and number (teams from the roster, else
  from the events), and shows the made baskets per team of the reviewed
  view. 1.0 review files load unchanged.

## Full run (`artifacts/runs/task_030_run/`, 2026-10-15)

`uv run basketvision run --enrolment artifacts/runs/task_027_enrolment
--player-list data/annotations/player_list.json --out
artifacts/runs/task_030_run`: 13 stages, about 50 min (hoop track 27 min,
detection 7.6 min, identity features 2.9 min, identities with overlay
3.2 min, shooters 1.1 min). 328 MB.

- Events: the same 9 events as TASK 021 (4 made, 3 missed, 2 uncertain);
  evaluation unchanged.
- Shooters on the 9 annotated shots: team 7 correct / 0 wrong / 2 null,
  number 4 / 0 / 5 — identical to TASK 029.
- Made baskets per shooter team: team_a 1, team_b 1, unknown 2 (the
  shooters of 2 made shots are null: one ambiguous, one ambiguous).

## Tests

363 pass: end-to-end `run` with the player stages (fake detector with a
player and a number, fake reader, synthetic enrolment and player list);
fusion with shooters through the full run; reviewed shooter (unit) and the
app correcting it (integration); pipeline stage names updated.
