# TASK 004 — Streamlit segment selector

## Dependencies and input

- TASKS 002–003 approved on 2026-10-12.
- Input: TASK 002 `video_report.json`, its local MP4, and the optional TASK 003
  contact sheet.
- Runtime dependencies: Streamlit and Pydantic.

## Minimum implementation

- Local Streamlit UI with cached metadata/contact-sheet preview and an opt-in
  video player positioned at a selected source timestamp.
- Create, edit, list, and remove segment definitions.
- In standard mode, require source-relative times, 2–5 minute duration, one
  `easy`, one `medium`, one `hard`, unique IDs, source bounds, and no overlap.
- In the user-approved short-video pilot mode, require exactly one 1–5 minute
  segment with an explicitly selected difficulty.
- Atomically persist `data/annotations/segments.json` without processing the
  whole video on every interaction.
- Show completion state and clear feasibility/errors.

## Tests and evidence

- Pydantic schema boundaries and invalid values.
- Overlap, duplicate ID/difficulty, and source bounds.
- Atomic storage roundtrip and malformed/source-mismatch inputs.
- Streamlit smoke test and demo screenshot.

## Non-goals

No segment extraction, ground-truth event annotation, frame stepping, model
work, inference, or video-content classification is part of TASK 004.

## Checkpoint

The adjusted real-data DoD requires the user to manually choose a pilot segment
and then approve the checkpoint. Stop before TASK 005 after selection.

## Results — 2026-10-12

- `uv sync --locked`: PASS, 48 packages resolved and 44 audited.
- `uv run pytest -q`: PASS, 38 tests in 1.25 seconds.
- Schema and atomic-storage implementation: complete.
- Streamlit editor: complete, including cached preview, opt-in video player,
  add/edit/remove, completion progress, and readable validation errors.
- Automated three-segment UI flow: PASS on a synthetic 900-second source.
- Real app smoke test: PASS on `data/raw/game.mp4` metadata.
- Pilot screenshot:
  `artifacts/runs/task_004_demo/segment_selector_pilot.png` (1600×1257).
- The source is 175.181 seconds, shorter than the 360-second mathematical
  minimum for standard mode. D008 records the user's approval of a distinct
  `short_video_pilot` mode with one 60–300 second segment.
- Pilot mode automated test: PASS; a 60-second synthetic selection is persisted
  with manifest schema 1.1 and reaches the complete state.
- Real manifest saved at `data/annotations/segments.json`: schema 1.1,
  `short_video_pilot`, `segment_01`, 4.000–64.000 seconds, difficulty `easy`,
  duration 60.000 seconds, empty notes. Validation reports `complete=True`.
- Manifest SHA-256:
  `6a7cba679053e8b867cd1616cc2fca105aa847a5c8e49f758f26e426a02fffde`.
- Saved-state screenshot:
  `artifacts/runs/task_004_demo/segment_selector_pilot_saved.png` (1600×1257).

Status: COMPLETED AND APPROVED. The user satisfied the checkpoint by instructing
the agent to proceed with TASK 005. This is an explicitly limited deviation
from the original three-class DoD, not a replacement for a future standard
evaluation.
