# Task 028 — Jersey-number reading (brought forward, D038)

**Status:** IN PROGRESS — waiting for the user's review of the 200 number
crops; the measurement runs after it.

## Authorization

After TASK 026 (no tracker kept identities) the user proposed identity by
team + jersey number, with the player list from the first 30 s and a test on
the rest, using both track IDs and identities. Claude proposed EasyOCR
`english_g2` (record in `docs/MODEL_LICENSES.md`: weights already on the
machine, MD5 matching the package, weights license not stated separately)
and measuring the reading first. The user answered "Procedi" (2026-10-14).
No download, no network.

## Done

- `basketvision players sample-number-crops` (`players/crops.py`): 200
  crops of v13 `number` boxes (confidence ≥ 0.3), half from the 1 fps
  sample, half from the shot windows, evenly spaced in time, margin 0.3 so
  the jersey shows. Output `data/annotations/number_crop_labels.json` +
  `number_crop_labels/` (gitignored).
- Contract `annotation/numbers.py` (reuses the team-crop contract; IDs
  `num_NNNN`, labels = digits, `illegible`, `not_number`).
- Claude's drafts, by eye on enlarged contact sheets, **without OCR**:
  119 numbers (2: 34, 0: 19, 6: 15, 22: 15, 3: 10, 34: 9, 64: 8, 11: 6,
  4: 2, 5: 1), 62 illegible, 19 not a number. Uncertain crops were drafted
  as illegible.
- Review app `apps/number_crops_app.py` (type digits, `?` illegible, `x`
  not a number; drafts pre-filled and marked).
- `basketvision players read-numbers` (`players/numbers.py` pure,
  `players/numbers_run.py`), `configs/number_reading.yaml`:
  - EasyOCR recognizer alone, offline, weights verified by SHA-256,
    digits only; a reading counts if it is 1-2 digits.
  - Variants: `gray`, `gray_or_inverted` (also the inverted image, for
    light digits on the navy jersey).
  - Single reading: sweep of OCR confidence, results by box height,
    detector confidence and sample set, confusions.
  - Temporal vote (shot-window crops): number boxes of the same TASK 026
    track within ±0.5 s; a number needs ≥ 3 agreeing readings with OCR
    confidence ≥ 0.5 and ≥ 60% of them.
  - Output `number_reading.json`, `report.md`, `errors.jpg`.
- A dry run on a scratch copy of the drafts (not ground truth, results not
  reported) checked the command on the real data: 2,067 number boxes,
  ≈ 10 ms per reading on CPU, 1:44 min in all.

## For the user

`uv run streamlit run apps/number_crops_app.py`: check every crop (5 pages
of 40), then mark the review completed. Then Claude runs:

```bash
uv run basketvision players read-numbers \
  --probe artifacts/runs/task_024_player_probe/player_probe.json \
  --tracks artifacts/runs/task_026_player_tracks_appearance/player_tracks.json \
  --out artifacts/runs/task_028_number_reading
```

## Tests

333 pass (318 before): `tests/unit/test_number_reading.py` (config,
normalization, vote, scoring, bands, crop contract, real recognizer on
rendered digits when the weights are cached, refusal of unverified
weights), `tests/integration/test_number_crops_app.py`, sampling → tracking
→ reading end to end in `tests/integration/test_player_probe.py` (fake
reader). Ruff clean.
