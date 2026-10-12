# TASK 010 — Configurable hoop ROI per scene

## Authorization and scope

Approved by the user on 2026-10-12. The COCO detector has no rim class
(D012), so the hoop position is initialized manually per scene. Propagation
between keyframes, drift checks and re-initialization belong to TASK 011.

## Implementation

- `basketvision.annotation.hoop`: Pydantic contract and atomic storage
  (`data/annotations/hoop_rois.json`, gitignored like the ground truth).
  - Each entry is a human observation at `keyframe_sec` with an explicit
    validity interval `[valid_from_sec, valid_to_sec)` on the source timeline.
  - `status: visible | not_visible`; a visible hoop needs `side: left|right`
    and an integer source-pixel box (≥ 8 px each side, inside the frame); a
    not-visible hoop cannot have a box.
  - Intervals must not overlap; outside every interval the hoop is
    **unknown** (`entry_at` returns `None`), never presumed.
  - Identity checks (source ID, frame size) on load and import.
  - `coverage(start, end)` reports visible / not visible / unknown seconds.
- `apps/hoop_roi_app.py` (separate Streamlit app, D016):
  - segment selection, 0.1 s time slider, accurate-seek source frame;
  - box editor with numeric `x1,y1,x2,y2`, prefilled from the entry being
    edited or the last earlier visible keyframe; live full-frame preview with a
    100 px coordinate grid and a zoom on the box;
  - status, side, validity interval (default: until the next entry or the
    segment end), notes, annotator; save/delete with atomic writes; JSON
    import/export; coverage metrics and an entry table.
- `basketvision hoop render --segment ID --out FILE.mp4`: overlay video of
  every native segment frame with the active ROI (green; thicker at the
  keyframe), "not visible" (yellow) or "UNKNOWN" (red), and source/local time.
- `video/overlay.py`: overlay MP4 writer shared with the TASK 009 benchmark.

## Verification — 2026-10-12

- `ruff check`: PASS. `pytest`: 132 passed (10 hoop schema/storage unit
  tests, 3 app/render integration tests on a synthetic 70 s video).
- App on the real project data, read-only: starts without exceptions, segment
  4–64 s shown as 60 s unknown, real frames rendered at 2204×1484; the grid
  places the right-hoop rim at 19 s around x 1250–1345, y 260–330.
- Render on the real `segment_01` with a throwaway technical-test ROI file in
  the session scratchpad (not saved under `data/annotations`): 1,996 frames
  in ≈1.6 min; unknown / visible / not-visible states displayed as expected.
  It also showed that around 30 s the camera faces the **left** hoop, i.e.
  several keyframes per segment will be needed.

## Pending (Definition of Done)

The ROIs themselves are a human annotation: the user marks keyframes in the
app, then reviews `hoop render` for `segment_01`. Until then TASK 010 is
implemented but not complete.

```bash
uv run streamlit run apps/hoop_roi_app.py
uv run basketvision hoop render --segment segment_01 \
  --out artifacts/runs/hoop_check/segment_01.mp4
```

## Limits

- One hoop per interval; if both hoops are ever visible together, only the one
  relevant to play can be recorded.
- Rectangle entry is numeric (no mouse drawing) to avoid a third-party
  Streamlit component; the coordinate grid and prefill make it practical.
- The preview shows the first decoded frame at/after the slider time.
- A box is constant within its interval; camera motion inside an interval is
  not compensated until TASK 011.

## Status

IMPLEMENTED — awaiting the user's ROI annotation and visual approval.
