# Task 025 — Ground truth for teams and shooters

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

## Tests

307 pass (295 before): `tests/unit/test_team_labels.py` (9),
`tests/integration/test_team_crops_app.py` (1), shooter save with the
1.0 → 1.1 upgrade in `test_annotation_app.py` (1), `sample-crops` end to end
in `test_player_probe.py` (1). Ruff clean.

## Limits

- Until the user reviews, the drafts are not ground truth: TASK 025's DoD
  (files complete, review marked by the user) is open.
- The drafts may anchor the reviewer; they are kept apart so the review can
  be audited against them.
- Two shots have no visible number; this is the expected `null`, not a gap.
- The annotation app warns about "vecchio campo 'anchor'" for every missed
  shot (pre-existing since TASK 006: it compares the anchor with the release
  when no rim crossing exists). Saving keeps the anchor unchanged; the
  warning can be ignored here.
