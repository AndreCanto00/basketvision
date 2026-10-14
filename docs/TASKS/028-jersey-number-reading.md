# Task 028 — Jersey-number reading (brought forward, D038)

**Status:** Completed, waiting for the user's approval — option 1 measured
(second round below).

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

336 pass (318 before TASK 028): `tests/unit/test_number_reading.py` (config, compatible numbers, closed-set resolve, jersey and yellowness,
normalization, vote, scoring, bands, crop contract, real recognizer on
rendered digits when the weights are cached, refusal of unverified
weights), `tests/integration/test_number_crops_app.py`, sampling → tracking
→ reading end to end in `tests/integration/test_player_probe.py` (fake
reader). Ruff clean.

## User review (2026-10-14)

Review completed: 8 of 200 drafts changed (6 illegible → number: 64, 3,
22, 2, 3, 22, 64; 1 number → illegible). Labels: 125 numbers (2: 35, 0: 19,
22: 17, 6: 15, 3: 11, 64: 10, 34: 9, 11: 6, 4: 2, 5: 1), 56 illegible,
19 not a number.

## Results (`artifacts/runs/task_028_number_reading/`)

200 crops; 2,067 number boxes read (crops + track frames), 9.3 ms per
reading on CPU, 38 s of OCR.

Single reading at OCR confidence ≥ 0.5 (125 legible crops; precision =
correct / read, accuracy = correct / legible):

| Variant | Correct | Wrong | Abstained | Precision | Accuracy | False readings on 75 not legible |
|---|---|---|---|---|---|---|
| `gray` | 76 | 10 | 39 | 0.88 | 0.61 | 18 |
| `gray_or_inverted` | 84 | 15 | 26 | 0.85 | 0.67 | 26 |

By jersey (`gray_or_inverted`, OCR ≥ 0.5; numbers 22/34/64/4 are the navy
team):

| Crops | Legible | Correct | Wrong | Abstained |
|---|---|---|---|---|
| White/red, all | 87 | 68 | 4 | 15 |
| White/red, detector ≥ 0.7 | 55 | 52 | 1 | 2 |
| Navy/yellow, all | 38 | 16 | 11 | 11 |
| Navy/yellow, detector ≥ 0.7 | 23 | 12 | 5 | 6 |

- **Detector confidence is the best filter:** boxes ≥ 0.7 are 81 of 200
  crops, 78 of them legible numbers; there `gray_or_inverted` reads 64
  correct, 6 wrong, 8 abstained (precision 0.91), with 2 false readings on
  the 3 not-legible crops. Most false readings come from boxes < 0.5 (49
  of the 75 not-legible crops).
- **The navy jersey is the weak point** (yellow italic digits): two-digit
  numbers lose a digit (34 → 3 or 4, 22 → 2 or 7) or gain one (22 → 72).
- **The temporal vote did not help** (accuracy 0.66 vs 0.73 single on the
  same 62 window crops). Causes seen in the per-crop counts: (1) a missing
  digit repeats over many frames (track 33: "2" × 29 for a 22), (2) the "0"
  jersey is read "0" or "00", (3) tracks that hold two players (track 68:
  "0" × 14 and "64" × 9 — the same track the crop-label check flagged in
  TASK 026), (4) frames where the number is turned give random digits.
  A plain majority on the text is therefore the wrong vote.

All figures come from the same 200 labels the readers are judged on: any
setting chosen from them needs checking on new labels.

## Possible next steps (for the gate)

1. Keep EasyOCR, with changes that need no new model: detector confidence
   ≥ 0.7; a colour channel for yellow digits on navy (e.g. a "yellowness"
   image instead of grey); a vote over the closed set of numbers in the
   player list, where "2" is compatible with "22" (a missing digit, not a
   contradiction) and a track holding two confirmed numbers is cut.
2. A small VLM (e.g. SmolVLM2) for the navy jerseys or all boxes: new
   download, proposal with licenses first.

## Second round: option 1 (user, 2026-10-14: "Ok con la 1")

Changes, no new model (`artifacts/runs/task_028_number_reading_v2/`,
`number_reading.json` 1.1):

- Single readings need detector confidence ≥ 0.7 (weaker boxes abstain);
  temporal votes use only number boxes ≥ 0.7.
- Jersey by the median brightness of the number box (≤ 85 = dark; navy
  boxes p95 65, white p5 80). New variant `jersey_colour`: grey on the light
  jersey, a "yellowness" image on the dark one.
- `resolve`: open set (plain majority) or closed set per jersey, where "2"
  is compatible with 22, "4" with 34/64, "00" with 0. A vote needs ≥ 3
  supporting readings, a unique best and ≤ 40% readings against it.
- The closed set is an **oracle**: the numbers labelled on crops of each
  jersey (dark: 0, 4, 22, 34, 64; light: 0, 2, 3, 5, 6, 11). It bounds what
  the real list from the first 30 s can give. Two white "0" crops in shadow
  were classed dark, so 0 entered the dark set.

Results at the operating point (125 legible crops; 62 window crops on a
track for the vote):

| Variant / set | Single correct / wrong / abstained | False readings (75 not legible) | Vote crops: single → vote correct / wrong |
|---|---|---|---|
| `gray_or_inverted` / open | 64 / 6 / 55 | 2 | 32 / 3 → 42 / 6 |
| `gray_or_inverted` / closed | **68 / 0 / 57** | 2 | 34 / 0 → **50 / 2** |
| `gray` / closed | 62 / 0 / 63 | 1 | 31 / 0 → 46 / 4 |
| `jersey_colour` / closed | 56 / 2 / 67 | 1 | 26 / 0 → 35 / 4 |

- The closed set removes every wrong single reading (6 → 0) and makes the
  vote useful: on the window crops it raises correct numbers from 34 to 50
  of 62, with 2 wrong.
- Navy jersey, single, closed: 16 correct, 0 wrong, 24 abstained of 40
  (before: 16 / 11 / 11). It is now cautious rather than wrong.
- The yellowness image is **worse** than the grey/inverted pair: not kept.
- The 2 wrong votes: a 22 voted "0" (17 readings "0" on a dark box; "0" is
  in the dark set only because of the shadowed white crops) and a 64 voted
  "34" (5 readings "34").
- The vote gives a number to 8 of 36 not-legible window crops. These are
  not necessarily wrong identities (the same track shows the number in
  nearby frames, e.g. num_0010 voted 64 next to num_0011 labelled 64), but
  they cannot be checked against these labels.
- Cost: 1,102 boxes, 8.3 ms per reading.

Limits: the settings and the oracle set come from the same 200 labels the
readers are judged on, so these figures are optimistic; the check on new
labels and with the real player list belongs to the identity task.
