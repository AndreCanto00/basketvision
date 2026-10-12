# TASK 003 — Frame sampler and contact sheet

## Dependencies and input

- TASK 002 approved on 2026-10-12.
- Input: a validated local MP4.
- System dependencies: `ffprobe` for the decoded-frame timeline and `ffmpeg` for
  JPEG extraction.
- Python dependency: Pillow for deterministic contact-sheet composition and
  timestamp labels because the installed FFmpeg lacks `drawtext`.

## Minimum implementation

- Add `basketvision video frames INPUT --every-sec N --out OUTPUT_DIRECTORY`.
- Select the first decoded frame at or after each source-relative target time.
- Use `best_effort_timestamp`/PTS metadata, never `frame_index / nominal_fps`.
- Export original-size JPEG frames without autorotation.
- Write `frames_manifest.json` with target time, observed source time, raw PTS,
  PTS time, time base, decode index, and selection offset.
- Write a JPEG contact sheet with visible source-time labels.
- Refuse existing output directories rather than overwrite artifacts.

## Tests

- Unit tests: interval boundaries and first-frame-at-or-after selection.
- Integration test: synthetic variable-frame-rate MP4, JPEG count, timestamp
  mapping, contact sheet, and output collision.
- Manual test: sample the TASK 002 real MP4 and inspect the generated sheet.

## Non-goals

No segment selection, Streamlit UI, annotation, ROI, detection, model work, or
content classification is part of this task.

## Checkpoint

Stop after TASK 003 evidence and wait for explicit approval before TASK 004.

## Results — 2026-10-12

- `uv run pytest -q`: final PASS, 19 tests in 0.51 seconds.
- Synthetic VFR integration test: PASS; four targets map to the first observed
  frame at or after each target, with non-negative offsets and retained PTS.
- Existing output test: PASS, exit 2 without overwrite.
- Real command: PASS; output at `artifacts/runs/task_003_frames/`.
- Real output: six full-size 2204×1484 JPEGs, `frames_manifest.json`, and a
  visually checked 960×490 contact sheet with six readable time labels.
- Actual sampled source times: 0.000000, 30.016667, 60.016667, 90.016667,
  120.000000, and 150.015000 seconds; maximum selection offset 0.016667 seconds.
- The first sampled frame contains the source player overlay; this is retained
  source evidence, not an added effect.
- Timed real run: 71.72 seconds wall, 126.39 seconds user CPU, 2.99 seconds
  system CPU, 244.406 MiB maximum RSS, 2.443× source-real-time throughput.
- One intermediate final-check test failed because its synthetic interval did
  not actually map two targets to one frame. The fixture interval was corrected
  from 0.5 to 0.25 seconds; no production behavior was changed for that failure,
  and the complete rerun passed.

TASK 003 is complete and TASK 004 has not been started.
