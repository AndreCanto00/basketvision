# Task 024 — Player and jersey-number feasibility probe (GATE)

## Authorization

The user approved TASK 023 and its three assumptions on 2026-10-13 and asked
to proceed with TASK 024 ("Approvo TASK 023 e le tre ipotesi, procedi con
TASK 024"). No new model, library or dataset: the basketball RF-DETR v13
already in the cache (D029, D030).

## Done

- `basketvision players probe` (`src/basketvision/players/probe.py` pure
  selection and statistics, `players/probe_run.py` decode, detector, sheets,
  report) with `configs/player_probe.yaml` (D034). `build_detector` accepts a
  per-build `classes` override.
- Run on the real video: `artifacts/runs/task_024_player_probe/`
  (`player_probe.json`, `report.md`, `players.jpg`, `numbers.jpg`,
  `numbers_by_shot.jpg`).

## Spot check before the run (6 frames, anecdote)

At 10, 18, 50, 87, 120, 143 s: 640² ≈ 60 ms/frame, 960² ≈ 115 ms, 1280² ≈
215 ms, with the same or fewer number boxes at the larger sizes; 704×1248 is
rejected by the backbone (square inputs only). The run uses 640² (D034).

## Results (label-free; floor 0.15, counted ≥ 0.3)

1,467 frames: 176 at 1 fps over the whole video, 1,329 in the 9 shot windows
(38 in both). MPS, 56 ms/frame mean (p95 58 ms), 87 s of model time, 2 min 36 s
in total.

| | 1 fps whole video | Shot windows |
|---|---|---|
| `player*` boxes per frame (min / p10 / p50 / p90 / max) | 4 / 7 / 11 / 14 / 15 | 7 / 10 / 11 / 13 / 17 |
| Referees per frame | 0 / 0 / 1 / 2 / 3 | 0 / 1 / 2 / 2 / 3 |
| `player` box height px | 32 / 183 / 265 / 403 / 581 | 45 / 200 / 263 / 384 / 543 |
| Number boxes (frames with ≥ 1) | 510 (165 of 176) | 4,613 (1,325 of 1,329) |
| Number box height px | 15 / 21 / 30 / 51 / 119 | 14 / 21 / 30 / 44 / 108 |
| Number boxes ≥ 24 px / ≥ 32 px high | 77% / 43% | 76% / 40% |
| Number boxes inside a player box (IoS ≥ 0.9) | 93% | 98% |
| Player boxes containing a number | 24% | 29% |

Number confidence bands (1 fps): 382 in 0.15–0.3, 160 in 0.3–0.5, 158 in
0.5–0.7, 192 ≥ 0.7. Every shot window has number boxes in nearly every frame
(per-shot median height 24–33 px); see `report.md` for the table.

## Visual reading of the contact sheets (Claude, not ground truth)

- **Two teams, clearly different jerseys:** white with red numbers and navy
  with yellow numbers. Referees wear grey/black.
- **Numbers:** in `numbers.jpg` (96 crops spread over heights) the crops at
  ≈ 25 px or more with confidence ≥ 0.5 are mostly legible at a glance (2, 0,
  3, 6, 11, 22, 34, 64). Below ≈ 20 px they are mostly blurred or ambiguous.
  Some boxes are partial (one digit of two, folded jersey). Some are false
  positives (blue fabric) and the two largest boxes (79–83 × 101–119 px) are
  chairs. In `numbers_by_shot.jpg` (8 most confident crops per window, 72) every
  window has legible crops; in event_0007 two of the eight are unreadable
  yellow blobs. A legible number in a window is **not** the
  shooter's number: often the same number (e.g. "2") dominates a window.
  Whether the shooter's own number is visible at the release is measured only
  in TASK 025/029.
- **Player boxes** include non-players: bench and spectators, a table
  official, a close-up person in the foreground, and referees labelled
  `player`. Team classification (TASK 027) must cope with them.
- `player-jump-shot` / `player-layup-dunk` / `player-in-possession` /
  `player-shot-block` are rare and weak (e.g. `player-layup-dunk` 0 boxes ≥
  0.7 in the windows; many small 35–50 px boxes), as found for jump-shot in
  TASK 020A.

## Judgment for the gate

Numbers look legible enough at this resolution to try zero-shot recognition:
most detected number boxes are 21–51 px high (p10–p90), and the larger
confident ones are readable by eye. A reliable reading needs boxes of at least
≈ 24 px and confidence ≥ 0.5, and confirmation over several frames. Every
number may still be missed when the shooter turns away or is occluded at the
release; `null` remains the answer then. Team colours are very distinct, so
team classification is the more robust part.

**Recommendation (user's decision at the GATE):** team + number, with the
number as best-effort (`null` when not confirmed), and team as the core
output.

## Tests

295 pass (284 before): `tests/unit/test_player_probe_stats.py` (9),
`tests/integration/test_player_probe.py` (end-to-end with a fake detector on
a synthetic video, overwrite refused), registry `classes` override (1). Ruff
check and format clean.

## Limits

- Label-free: no number box or reading is verified; all sizes are of detector
  boxes. My visual reading is an anecdote from 96 + 72 crops.
- One recording, one camera; the zoom level here (players ≈ 260 px high)
  makes numbers larger than a wide shot would.
- Players per frame include non-players (bench, staff, spectators).
