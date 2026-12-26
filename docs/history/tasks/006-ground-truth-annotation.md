# TASK 006 — Manual ground-truth annotation

## Dependencies and input

- TASK 004 pilot selection and TASK 005 extraction approved.
- Source selection: `segment_01`, source interval 4.000–64.000 seconds.
- Extracted clip: `data/segments/segment_01.mp4`.
- Output target: `data/annotations/ground_truth.json`.
- Existing Streamlit/Pydantic dependencies; system FFmpeg for opt-in frame
  preview. No new dependency or model asset.

## Minimum implementation

- Extend the local Streamlit application without processing the whole source on
  every interaction.
- Select a segment, navigate a normalized local cursor, and display its exact
  source-time mapping.
- Keep the segment player and scrubbable timeline visible. Accept player-local
  event times and convert them automatically to source time.
- Offer ±0.1 second controls, approximate 30 fps stepping, numeric millisecond
  input, and opt-in FFmpeg frame rendering.
- Create, edit, list, review, and remove `made|missed|uncertain` annotations.
- Preserve unknown release/rim-crossing times as `null`; derive the required
  source-time event anchor from the observed passage through the basket, or ask
  for a plainly labelled visible reference near the rim when that passage is
  unavailable. Keep release separate and require a note that explains a manual
  reference, as well as uncertainty/non-evaluable scenes.
- Atomically autosave event and segment-review actions.
- Validate and atomically import JSON; export the current validated JSON.
- Require explicit per-segment human completion plus individual event review.

## Tests and evidence

- Schema validation for nullable timestamps, temporal order, source/segment
  bounds, duplicate IDs, uncertainty and observability semantics.
- Storage roundtrip, upsert, removal, segment review, atomic persistence, and
  source-compatible import.
- Streamlit smoke test against an extracted segment.
- Streamlit end-to-end test saves a reviewed synthetic `made` event, records
  release/rim crossing, completes review, and reaches complete state.
- Real editor and precision-frame path checked against TASK 005 output.

## Non-goals

No automatic event inference, detection boxes, model inventory/download,
training, ROI work, metrics, clips, montage, or highlight generation is part of
TASK 006.

## Results — 2026-10-12

- `uv sync --locked`: PASS, 48 packages resolved and 44 audited.
- Targeted TASK 006 tests: PASS, 13 tests in 0.92 seconds.
- Full suite after the completed real annotation: PASS, 63 tests in 3.69
  seconds.
- Real application health endpoint: PASS on `127.0.0.1:8501`.
- Browser check: one visible HTML video element with timeline controls.
- Real extracted-segment/source mapping validation: PASS.
- Precision-frame check at local 30.000 seconds: valid JPEG, 106,291 bytes,
  JPEG SOI/EOI markers present, no UI error.
- Demo screenshot: `artifacts/runs/task_006_demo/ground_truth_editor.png`,
  1600×1257, SHA-256
  `51fd2a416d1fab0a0b7a6d2af2914a0f3c29406f8ebbfa9341aeda850df4fddf`.
- No real annotation was generated automatically. The user completed and
  reviewed two real events in the 60-second pilot: one `made` and one `missed`.
  The `missed` event preserves `rim_crossing_sec: null`, uses the observed rim
  contact as its declared anchor, and includes an explanatory note.
- The explicit review for `segment_01` is complete; schema state reports
  `is_complete=true` with no pending segments.
- Ground-truth SHA-256:
  `6059b252968401653f3c94d985964bb30adde48fc6cb62f805de15b4131fe84e`.

Status: COMPLETED and approved by the user on 2026-10-12. The implementation,
real pilot annotations, and explicit segment review are complete. Approval was
given before TASK 007 began.
