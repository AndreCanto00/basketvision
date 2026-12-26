# Task 026 — Player tracking

**Status:** CLOSED as fragments (D038) — the user found identity switches (shots 2, 5, 6, 8, 9); an appearance tracker was tried (D037); identity now comes from team + jersey number, the trackers give fragments.

## Authorization

The user approved TASK 025 on 2026-10-14 and asked to proceed with TASK 026.
Offered three trackers (own ByteTrack-style code, `supervision.ByteTrack`
deprecated in the installed 0.30.9, or the new `trackers` package), the user
chose `supervision.ByteTrack` (D036). No download: `supervision` 0.30.9 (MIT)
was already installed; it is now a direct dependency `<0.31`.

## Done

- `basketvision players track` (`src/basketvision/players/tracking.py` pure,
  `players/tracking_run.py`), `configs/player_tracking.yaml`.
- Detections: the TASK 024 probe, every native frame of the 9 shot windows,
  classes `player*` and `referee` (floor 0.15). Class-agnostic duplicate
  suppression (IoU ≥ 0.7) before tracking.
- Camera compensation: phase-correlation shift per frame, restarted at each
  window, cumulative offset subtracted from the boxes before ByteTrack;
  stored boxes are the observed source-pixel detections.
- Output `artifacts/runs/task_026_player_tracks/`: `player_tracks.json`
  (contract in `docs/DATA_CONTRACTS.md`), `report.md`, `player_tracks.mp4`
  (the 9 windows one after the other, 1,329 frames, IDs on coloured boxes,
  `R` = referee by majority vote, grey = confident detections outside every
  track).

## What changed during the task

The first run produced long duplicate tracks in windows 3, 5, 7, 9 (75–123
frames): the detector puts both a `referee` and a `player` box on the same
referee and ByteTrack is class-agnostic. Duplicate suppression removed them
(duplicate frames 0 in every window; referee tracks 16 → 12). A coverage
count that still included suppressed boxes was corrected.

## Results (label-free)

| | Value |
|---|---|
| Frames / windows | 1,329 / 9 |
| Tracks | 137 (125 player, 12 referee) — 13–19 per window |
| Tracks covering the whole window | 6–10 per window |
| Starts / ends inside a window (fragmentation or people entering/leaving) | 37 / 34 |
| Short tracks (< 0.5 s) | 14 |
| Confident boxes (≥ 0.5, after suppression) in a track | 13,674 of 14,188 (96%) |
| Duplicate frames | 0 |
| Possible identity switch (jump > 0.5 box heights) | 1: event_0003 track 32 at 67.85 s |
| Camera shift unreliable | 2 frames (event_0001) |
| Time | 103 s (two decodes + tracking + video) |

Per-window table in `report.md`. The first two frames of each window have no
tracks (`minimum_consecutive_frames` = 3).

## Claude's spot check of the overlay (anecdote)

- event_0005, 4 frames 1 s apart: the same IDs stay on the same people;
  track 62 that seemed to move between players is one player running across
  (largest compensated step 0.15 box heights).
- event_0003 around the shot: the shooter (B #4) is track 30 continuously
  through the release; the flagged track 32 starts in the crowd under the
  rim.
- A foreground referee is labelled `player` by majority (track 68 in
  event_0005): the detector calls him `player`; team classification must
  still exclude him (TASK 027).

## For the user (DoD)

Watch `artifacts/runs/task_026_player_tracks/player_tracks.mp4` (≈ 44 s at
30 fps) and check, per shot, whether the shooter keeps one ID from before the
release until the ball is in the air, and note any ID switch you see
(window, time, IDs).

## Tests

315 pass (307 before): `tests/unit/test_player_tracking.py` (7: config,
duplicate suppression, offsets, identities kept through a 70 px/frame pan —
0 tracks without compensation —, summary, jump flag, referee votes),
probe → tracking end to end in `tests/integration/test_player_probe.py` (1).
Ruff clean.

## Limits

- Untuned parameters; tracks only inside the shot windows.
- `supervision.ByteTrack` is removed in 0.31: an upgrade needs a migration.
- No identity check against labels: the fragmentation counts mix real
  splits with people entering or leaving the picture.

## User check and second attempt (2026-10-14)

The user watched `player_tracks.mp4` and found identity switches in shots
2, 5, 6, 8 and 9 (DoD not met), advising other trackers. The user chose an
own appearance-aware tracker (D037).

| Run | Tracks | Confident boxes tracked | Tracks holding both teams (crop labels) |
|---|---|---|---|
| ByteTrack (`task_026_player_tracks_bytetrack`) | 137 | 13,674 / 14,188 | 4 (9, 21, 78, 93) |
| Appearance (`task_026_player_tracks_appearance`) | 199 | 14,153 / 14,188 | 3 (9, 68, 120) |

The crop-label check uses the 185 reviewed crops that fall in the windows
(170 / 151 attached to a track point); it sees only cross-team switches.
Claude's look at the shooters (crops of the overlay around the release):
shot 5 — no swap with the appearance tracker, but the shooter gets a new
ID at the jump; shot 9 — the shooter, hidden behind a team-mate, reappears
with a new ID in both trackers. The three remaining conflicts are boxes
that cover two overlapping players.

Tests: 318 pass (crossing jerseys, appearance gate, both methods through a
fast pan).

## Outcome (2026-10-14)

The user proposed recognizing players (team + number, list from the first
30 s, test on the rest) instead of asking the tracker to keep identities,
using both track IDs and identities (D038). The trackers of this task are
kept as the fragment source; the appearance tracker's
`player_tracks.json` feeds the temporal vote of TASK 028.
