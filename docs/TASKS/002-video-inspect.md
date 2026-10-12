# TASK 002 — Video inspect and input validation

## Dependencies and input

- TASK 001 approved on 2026-10-12.
- Input: one user-provided MP4, normally under `data/raw/`.
- System dependency: `ffprobe`; `ffmpeg` is used only to generate the synthetic
  integration-test fixture.

## Minimum implementation

- Validate that the input exists, is a regular `.mp4` file, and can be probed.
- Run `ffprobe` without decoding or visually analysing the recording.
- Calculate SHA-256 and a stable source ID.
- Record container duration, dimensions, nominal and average frame rates, video
  codec, rotation, time-base/PTS fields, and audio stream metadata when present.
- Write `<out>/video_report.json` without silently replacing an existing report.
- Expose `basketvision video inspect INPUT --out OUTPUT_DIRECTORY`.

## Tests and evidence

- Unit tests cover metadata conversion, rationals, rotation, and missing video
  streams.
- Integration tests generate a small synthetic MP4 with audio, exercise the CLI,
  validate the report, reject an invalid input, and reject an existing output.
- A manual run against the user-provided recording is required for completion.

## Results — 2026-10-12

- `uv run pytest -q`: PASS, 11 tests in 0.29 seconds.
- Synthetic fixture: PASS, H.264/AAC, 160×120, 25 fps, approximately one second.
- Invalid file: PASS, exit 2 with a clear ffprobe error.
- Existing output: PASS, exit 2 without overwrite.
- The supplied `data/raw/video_raw.mov` was a completed QuickTime file with one
  H.264 stream. It was stream-copy remuxed, without re-encoding, to
  `data/raw/game.mp4` to meet the normative input contract.
- Real inspect command: PASS; report at
  `artifacts/runs/task_002_probe/video_report.json`.
- Real source metadata: 2204×1484, H.264 Main level 5.1, 175.18099 seconds,
  5910 frames, nominal 60 fps, average 33.736406968 fps, no audio, rotation
  unavailable (`null`), time base `1/19200`, start PTS 0.
- SHA-256:
  `56c2401a02c71922996322db60df2511197950ba706a77e992acc854261f09e2`.

The nominal/average frame-rate difference is evidence that later timestamped
operations must use PTS rather than `frame_index / nominal_fps`; it is not used
here to analyse visual content.

## Non-goals

No frame sampling, contact sheet, content inference, ROI, annotation, model
download, or video analysis is part of this task.

## Checkpoint

Stop after recording test evidence and wait for explicit approval before TASK
003. TASK 002 is complete and TASK 003 has not been started.
