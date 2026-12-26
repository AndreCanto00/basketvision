# Task 023 — Contracts, roster and schema 1.1

First task of the teams/players extension
(`docs/history/SPEC_EXTENSION_TEAMS_PLAYERS.md`).

## Authorization

The user asked on 2026-10-13 to run only TASK 023. At the start of the task
the user chose (D033): ground truth schema **1.1** (the spec's "1.2" was a
skipped version), the contracts written by later tasks only as **drafts in
the docs**, and the fusion stage **still writing `events.json` 1.0** until
TASK 030.

## Done

1. **Scope extension** recorded in D033 (refers to D027): team and jersey
   number of the shooter, roster names, made shots per team; points, score,
   OCR of the scoreboard and biometrics stay excluded.
2. **`roster.json` 1.0** — `src/basketvision/annotation/roster.py`: two
   teams (`team_id`, name, jersey-colour description, optional
   `{number, name}` players, numbers as text), bound to the source video,
   atomic storage, `player_id_for` (`<team_id>#<number>`),
   `RosterManifest.check_shooter` for cross-file checks, one-player-per-line
   parser for the editor.
3. **`ground_truth.json` 1.1** — `annotation/schema.py`: `shooter_reviewed`,
   `shooter_team_id`, `shooter_jersey_number`; 1.0 files load and save
   unchanged (shooter keys stripped on output), a 1.0 file refuses shooter
   annotations until `upgraded()`; new files are 1.1.
4. **`events.json` 1.1** — `events/schema.py`: nullable `shooter` (track,
   team, number, roster name, method, heuristic scores with
   `score_is_calibrated_probability: false`, evidence frames, provenance);
   top-level `team_id` / `player_id` must mirror it; `points` stays `null`;
   1.0 files load and re-serialize byte-identical; the writer default stays
   1.0.
5. **Roster editor** — "Roster delle squadre" section at the end of
   `apps/annotation_app.py` (shown even before segments are complete): team
   table, add/edit/delete a team, players as `number [name]` lines, errors
   shown without writing.
6. **Docs:** `docs/DATA_CONTRACTS.md` (GT 1.1, roster, events 1.1, draft
   contracts for `player_tracks.json`, crop labels and shooter corrections),
   D033, the "1.2" typo corrected in the extension spec, README / ARCHITECTURE
   / CLAUDE.md.

## Tests

- 284 pass (248 before). New: `tests/unit/test_roster.py` (16),
  `tests/unit/test_events_schema.py` (15), 4 ground-truth 1.1 tests in
  `tests/unit/test_ground_truth.py`, `test_annotation_app_edits_the_roster`
  (two teams saved through the app, invalid player line refused without a
  write). The existing app test now expects a new ground truth at 1.1 with
  unannotated shooter fields. Ruff check and format clean.

## Compatibility check on the real files

- Every `events.json` under `artifacts/runs/` (task 015, 020A, 021 basketball
  and COCO) and `docs/examples/events.json`: all schema 1.0, reloaded and
  re-serialized **byte-identical**.
- `data/annotations/ground_truth.json` (1.0, 9 shots) and the backup (1.0,
  2 shots): byte-identical after reload.
- The annotation app loads on the real data with no error (ground-truth
  section and empty roster "0/2"); SHA-256 of every file in
  `data/annotations/` unchanged before/after. No `roster.json` was created:
  the user fills it in (TASK 025).

## Limits

- The roster is not filled yet; no shooter is annotated or predicted.
- Team IDs in the ground truth are checked against the roster only where a
  task uses both files (`check_shooter`), not inside the ground-truth schema.
- The shooter fields of `events.json` 1.1 are a contract: methods, scores and
  evidence will be defined by TASK 026–029 and may be refined there with a
  recorded decision.
