# Task 025 — Ground truth for teams and shooters

**Status:** completed by the user's review on 2026-10-13; awaiting approval.

## Authorization

On 2026-10-13 the user approved TASK 024, chose team + number at its gate
and asked to proceed with TASK 025, asking why the annotation must be
theirs. After the explanation (a ground truth must be a human assertion,
independent of the methods it measures) the user chose "Bozza mia + tua
revisione": Claude drafts, the user reviews (D035). The user has no roster
and asked for "Squadra A" / "Squadra B" chosen by Claude.

## Done (tools and drafts; the review is the user's)

1. **Roster** `data/annotations/roster.json`: `team_a` "Squadra A" (white
   jersey, red numbers), `team_b` "Squadra B" (dark blue jersey, yellow
   numbers), no players; annotator recorded as Claude, user-authorized.
2. **Crop sampling** `basketvision players sample-crops`
   (`src/basketvision/players/crops.py`): 300 crops of `player*` / `referee`
   boxes ≥ 0.3 from the TASK 024 probe (150 from the 1 fps sample, 150 from
   the shot windows, evenly spaced in time), saved from source pixels in
   `data/annotations/team_crop_labels/` with
   `data/annotations/team_crop_labels.json` (contract in
   `docs/DATA_CONTRACTS.md`, module `annotation/teams.py`).
3. **Crop drafts:** Claude labelled the 300 crops by eye from numbered sheets
   (main person of each box): `team_a` 106, `team_b` 89, `referee` 43,
   `other` 27, `not_evaluable` 35. 16 referees were detected as `player`;
   7 boxes of the `referee` class show other people or are not evaluable.
4. **Shooter drafts** `data/annotations/shooter_drafts.json`, from
   full-resolution frames around each annotated release with the TASK 021
   ball track overlaid, and zooms:

   | Shot | Label | Draft team | Draft number | Seen |
   |---|---|---|---|---|
   | event_0001 | made | A | 0 | drive and layup; 0 legible at 17.98 / 18.50 s |
   | event_0002 | missed | B | – | right-wing jumper, seen from the front (release ≈ 42.9 s, annotated 42 s) |
   | event_0003 | missed | B | 4 | drive; 4 on the back at 67.08 / 67.48 s |
   | event_0004 | missed | A | 0 | pull-up jumper |
   | event_0005 | made | B | 4 | drive; 4 at 87.30 / 87.48 s |
   | event_0006 | missed | A | 2 | dribble jumper |
   | event_0007 | missed | B | 22 | catch and shoot; 22 at 120.98 s |
   | event_0008 | made | A | 6 | drive; 6 at 142.75 s |
   | event_0009 | made | B | – | close shot under the rim, seen from the front |

   Number legible in the draft for 7 of 9 shots; the shooter faced the
   camera in the other two.
5. **Review tools:**
   - `apps/annotation_app.py`: per shot, "Squadra del tiratore" (roster),
     "Numero di maglia", "Tiratore revisionato", with Claude's draft shown
     and pre-filled. Without the tick nothing is saved; with it the ground
     truth is upgraded from 1.0 to 1.1 (`upgraded()`).
   - `apps/team_crops_app.py` (new): pages of 30 crops pre-filled with the
     draft; "Salva questa pagina come revisionata" stores the human labels;
     a completion review closes the file.

## How the user completes the task

```bash
uv run streamlit run apps/annotation_app.py   # 9 shots: check team/number, tick, save
uv run streamlit run apps/team_crops_app.py   # 10 pages of crops, then close the review
```

## User review (the ground truth)

- **Shooters** (`ground_truth.json`, now schema 1.1, complete): all 9
  reviewed. 7 equal to the draft. The user added the two numbers the draft
  left `null`: event_0002 → B #34, event_0009 → B #21. In the frames Claude
  examined these shooters face the camera, so the number is not legible at
  the release; it comes from the user's knowledge of the video. Final: A 4
  shots (#0 ×2, #2, #6), B 5 shots (#4 ×2, #22, #34, #21); every shooter
  has a number.
- **Crops** (`team_crop_labels.json`, complete, reviewer `user`): 300/300
  reviewed. Final labels: `team_a` 105, `team_b` 89, `referee` 44,
  `not_evaluable` 36, `other` 26. 8 of 300 differ from the draft, none
  between the two teams: crop_0018 and crop_0101 not_evaluable → other;
  crop_0125 and crop_0186 team_a → not_evaluable; crop_0138 and crop_0149
  other → not_evaluable; crop_0197 other → referee; crop_0287
  not_evaluable → team_a. The agreement (292/300) is between the draft and a
  review that started from it: an anecdote, not an accuracy of the draft.

## Tests

307 pass (295 before): `tests/unit/test_team_labels.py` (9),
`tests/integration/test_team_crops_app.py` (1), shooter save with the
1.0 → 1.1 upgrade in `test_annotation_app.py` (1), `sample-crops` end to end
in `test_player_probe.py` (1). Ruff clean.

## Limits

- The drafts may anchor the reviewer; they are kept apart so the review can
  be audited against them.
- Two shooters' numbers (event_0002 #34, event_0009 #21) are not legible
  at the release; an automatic method can only get them by following the
  player over time (TASK 026/028/029).
- The annotation app warns about "vecchio campo 'anchor'" for every missed
  shot (pre-existing since TASK 006: it compares the anchor with the release
  when no rim crossing exists). Saving keeps the anchor unchanged; the
  warning can be ignored here.
