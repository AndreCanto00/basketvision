# TASK 018 — Montage generator

## Authorization and scope

Approved by the user on 2026-10-13 ("yes go on"), which also approves TASK
017 with the 5 s / 2 s window. Join the `made` clip windows into one
chronological H.264 montage without effects, merging overlaps so no footage
repeats, keeping audio when present, with a manifest mapping source and
output times; `uncertain` and `missed` are never included; no made event must
not crash.

## Implementation (D025)

- `configs/montage.yaml`: `encoding_config: configs/clips.yaml` (same codec
  settings as the clips), `merge_gap_sec: 0.0`, duration tolerance 0.2 s.
- `export/montage.py`, `basketvision export montage --events events.json --out
  DIR [--video PATH]`:
  - made windows sorted and merged when overlapping or touching (or within
    `merge_gap_sec`); each piece lists the events it covers;
  - one FFmpeg run: one accurately seeked input (`-ss`/`-t`) of the source per
    piece, `setpts` (`asetpts` for audio), `concat` filter, a single encode at
    the original resolution (no joins of separately encoded files);
  - piece placement from the source PTS: first frame at or after the piece
    start, duration up to the first frame at or after its end, output
    start/end = running sum → `montage_manifest.json` time map;
  - checks: encoded duration vs the sum of pieces, H.264, resolution, AAC and
    audio/video drift when the source has audio;
  - no made event: no MP4, `status: "empty"`, explicit README, exit 0.
- `video/sampling.read_presentation_times`: frame presentation times from
  packet timestamps (no decoding). On the 2:55 source it returns the same
  5,910 times as the decoding `read_frame_timeline` (max difference 0) in
  0.1 s instead of 59 s; used by the montage and now by the clip export.

## Verification — 2026-10-13

- `ruff check`: PASS. `pytest`: 226 passed (5 montage tests on synthetic 40 s
  videos with and without audio: overlapping made windows merged (2–9 s +
  6–13 s → one 11 s piece), uncertain/missed excluded, 18 s montage, output
  offsets, AAC drift ≤ 0.1 s, the montage frame at each piece start equals the
  source frame at the piece's first frame (mean pixel difference < 3), empty
  result without crash, merge/placement unit checks, packet times equal the
  decoded timeline).
- Real run (`artifacts/exports/task_018_montage/`, 3.9 s wall time; the first
  version decoded the whole timeline and took 63 s):

| Piece | Events | Source (s) | First frame (s) | Output (s) |
|---:|---|---|---:|---|
| 1 | ev_0001 | 14.520–21.520 | 14.550 | 0.000–7.000 |

  `highlights.mp4`: 6.983 s, 2204×1484, H.264, no audio (none in source);
  ev_0002 (missed) excluded. With one made basket the montage equals the
  made clip; merging is exercised by the tests.

## Known limitations

- One made event on the pilot segment: the montage is a single piece.
- `merge_gap_sec: 0` keeps a hard cut between pieces that are close but do
  not touch.

## Status

IMPLEMENTED — awaiting the user's review of `highlights.mp4` and approval.
