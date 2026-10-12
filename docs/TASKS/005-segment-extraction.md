# TASK 005 — Segment extraction lossless-timestamp-aware

## Dependencies and input

- TASK 004 approved by the user's instruction to proceed.
- Source: `data/raw/game.mp4`.
- Approved selection: `data/annotations/segments.json`, schema 1.1,
  `short_video_pilot`, source interval 4.000–64.000 seconds.
- System FFmpeg/ffprobe 8.1.1; no new Python dependency.

## Minimum implementation

- `basketvision video extract INPUT --segments MANIFEST --out DIRECTORY`.
- Validate source identity, duration, manifest completeness, and destination.
- Default precise H.264 extraction with optional audio preservation.
- Optional stream copy, explicitly marked as keyframe-limited.
- Atomic output-directory publication and no silent overwrite.
- Output inspection, checksum, duration tolerance, and explicit conversion
  between normalized local time, media PTS, and source-relative time.

## Tests and evidence

- Unit tests for time-mapping roundtrip, boundaries, non-finite values, and
  out-of-range values.
- Synthetic 61-second H.264/AAC input with a non-keyframe selection start:
  precise output keeps audio and passes ±0.1 second duration tolerance.
- Stream-copy integration test verifies the keyframe-limited declaration.
- Existing-output refusal produces exit code 2 and a readable error.
- Real output is fully decoded and visually sampled at local 0/20/40 seconds.

## Non-goals

No event annotation, frame stepping UI, detection, model work, inference,
content classification, or highlight export is part of TASK 005.

## Results — 2026-10-12

- `uv sync --locked`: PASS, 48 packages resolved and 44 audited.
- Targeted tests: PASS, 14 tests in 2.37 seconds.
- Full suite: PASS, 52 tests in 3.71 seconds.
- Real command:
  `uv run basketvision video extract data/raw/game.mp4 --segments
  data/annotations/segments.json --out data/segments`.
- Output: `data/segments/segment_01.mp4`, H.264, 2204×1484, 60.000 seconds,
  52,558,075 bytes, 1,996 frames, no audio (source has no audio).
- Requested source interval: 4.000–64.000 seconds; measured duration error:
  0.000 seconds against the ±0.1 second precise-mode tolerance.
- Output SHA-256:
  `1bc96f05314ed114031b2860814913714c300014509523438e3800970289b2cd`.
- Container/video start PTS: 0.066016 seconds; stored explicitly as the media
  PTS origin while normalized local time remains 0.000–60.000 seconds.
- Alignment validation over the first five seconds against source time 4.000:
  SSIM 0.995000.
- Extraction elapsed: 32.455 seconds; full CLI wall time: 33.31 seconds; maximum
  resident set reported by `/usr/bin/time -lp`: 1,333,903,360 bytes.
- Full-video decode: PASS with no FFmpeg errors.
- Visual check:
  `artifacts/runs/task_005_segment_check/contact_sheet.jpg`; frames at local
  0/20/40 seconds are coherent and usable.
- Listening check: not applicable because both inspected source and output have
  no audio stream. Synthetic integration coverage verifies AAC preservation.

Status: COMPLETED AND APPROVED. The user satisfied the checkpoint by instructing
the agent to proceed with TASK 006.
