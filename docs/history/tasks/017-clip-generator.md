# TASK 017 — Clip generator

## Authorization and scope

Approved by the user on 2026-10-13 ("ok procediamo così cominciamo a vedere
dei risultati visivi e valutiamo"), which also approves the TASK 016 baseline.
Export one clip per `made` event, `uncertain` events to a review directory,
`missed` only on debug opt-in; deterministic bounds and names, robust FFmpeg,
audio sync checked, individual clips distinct from the montage (TASK 018).

## Implementation (D023)

- `configs/clips.yaml`: H.264 (`libx264`, preset medium, CRF 18,
  yuv420p), AAC 192k when the source has audio, duration tolerance 0.15 s,
  audio/video drift tolerance 0.1 s, FFmpeg timeout.
- `export/clips.py`, `basketvision export clips --events events.json --out DIR
  [--include-missed] [--video PATH]`:
  - window = the event's `clip` from `events.json` ([anchor − 8, anchor + 4]
    clipped to the source); layout `made/`, `review/`, `debug_missed/`;
  - names `ev_NNNN_<status>_<anchor>s.mp4` from the unique event ID (no
    collisions); overlapping windows are still exported individually and
    listed in `overlaps_with`;
  - accurate seek + re-encode at the original resolution, no filters, VFR
    timing passed through, metadata stripped, audio mapped only if present;
  - every clip probed: duration vs window, H.264, resolution, AAC and drift
    when the source has audio, no audio otherwise; any failure aborts the
    export (staging directory, nothing moved into place);
  - `clips_manifest.json`: per clip path, SHA-256, source window,
    `first_frame_source_sec` (clip time 0 = first source frame at or after the
    window start; source time = first frame + clip time), anchor and its
    offset in the clip, probe, checks, encode time; events file SHA-256 and
    run ID, source video info, config, FFmpeg version, events not exported;
    `README.md` table.
- `utils/process.tool_version` (shared with segment extraction).

## Verification — 2026-10-13

- `ruff check`: PASS. `pytest`: 220 passed (5 export tests on synthetic 30 s
  videos with and without an AAC track: layout and status routing, start and
  end clipping (7 s and 10 s clips), 12 s clip with the anchor at 8.0 s,
  overlap listing, codecs/resolution, audio drift ≤ 0.1 s, missed only with
  `--include-missed`, wrong video refused without leftovers, check failures).
- Real run (`artifacts/exports/task_017_clips/`, FFmpeg 8.1.1, source
  2204×1484 without audio, ≈10 s wall time):

| Event | Status | Clip | Window (s) | First frame (s) | Anchor in clip (s) | Duration (s) |
|---|---|---|---|---:|---:|---:|
| ev_0001 | made | `made/ev_0001_made_0019.520s.mp4` | 11.520–23.520 | 11.550 | 7.970 | 11.933 |
| ev_0002 | missed (debug) | `debug_missed/ev_0002_missed_0044.150s.mp4` | 36.150–48.150 | 36.150 | 8.000 | 12.000 |

- Frame alignment checked against the source (mean absolute pixel
  difference): clip frame 0 ↔ source 11.550 s (0.77), mid clip ↔ 18.050 s
  (0.94), last frame ↔ 23.483 s (0.96), neighbours ≥ 3.6; 430 clip frames vs
  431 source frames in the window. The clip starts at 11.55 s because the
  screen recording has no distinct frame between 11.517 and 11.55 s.
- Visual check of the made clip around 7.6–8.3 s: the ball enters the rim and
  drops through the net at the anchor.

## Window change — 2026-10-13 (D024)

After watching the first clips the user asked for 5 s before and 2 s after the
anchor. Only `configs/event_fusion.yaml` changed; `events.json`, the
evaluation (unchanged: TP 1, FP 0, FN 0) and the clips were regenerated:

| Event | Status | Clip | Window (s) | First frame (s) | Anchor in clip (s) | Duration (s) |
|---|---|---|---|---:|---:|---:|
| ev_0001 | made | `made/ev_0001_made_0019.520s.mp4` | 14.520–21.520 | 14.550 | 4.970 | 6.983 |
| ev_0002 | missed (debug) | `debug_missed/ev_0002_missed_0044.150s.mp4` | 39.150–46.150 | 39.150 | 5.000 | 7.000 |

The annotated releases (18 s and 42 s) remain inside the clips; a contact
sheet of the made clip shows the build-up, the jump shot and the ball through
the net.

## Speed-up — 2026-10-13 (TASK 018)

The clip export now reads frame times with `read_presentation_times` (packet
timestamps, identical to the decoded timeline on this source): 6 s instead of
≈ 65 s for the two clips; outputs unchanged.

## Known limitations

- The source has no audio, so the AAC path is verified only on synthetic
  videos.
- Re-encoding (CRF 18) is not bit-identical to the source.

## Status

COMPLETED — approved by the user on 2026-10-13 with the 5 s / 2 s window (D024).
