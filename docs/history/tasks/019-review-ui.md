# TASK 019 — Debug overlay and review UI

## Authorization and scope

Approved by the user on 2026-10-13 ("Ok procedi"), which also approves TASK
018. Overlay video with observed vs interpolated ball boxes and trails, hoop
ROI, event labels and status; a Streamlit list of events with timestamp jumps,
review of uncertain clips and corrections saved to a separate
`reviewed_events.json` without silently changing the predictions. The user
also asked to test later on the whole 2:55 video (next step, see below).

## Implementation (D026)

- `export/debug_video.py`, `basketvision export debug-video --events
  events.json --out DIR [--width]`: from `run.inputs` it rebuilds and verifies
  (SHA-256) the chain shots → candidates → hoop/ball tracks per segment and
  renders every native frame: hoop box with status (green); chosen ball
  orange when observed, yellow `INTERP` when interpolated, with a trail
  coloured the same way; static tracks purple; header with source time, the
  candidate window and its rule decision with reasons (also `not_a_shot`),
  the event with status and a coloured border at the `ANCHOR`.
  `debug_manifest.json` records the events SHA-256, legend and per-segment
  video (frames, first frame time, nominal fps).
- `review/reviews.py`: `ReviewManifest` bound to one `events.json` by
  SHA-256 (refused if it changed), one review per predicted event
  (status `made`/`missed`/`uncertain`/`not_a_shot`, optional corrected time,
  note, reviewer, time) and additions `add_NNNN` for missed shots;
  `effective_events` gives the reviewed view with origin
  prediction/corrected/added; atomic saves.
- `apps/review_app.py` (Streamlit, Italian UI like the other apps): event
  table (status, predicted status, time, origin, note) with status filter;
  per event the details, review reason, the exported clip (or the source from
  the clip start) and the debug video started just before the clip; a
  correction form and an "add a missing shot" form; `events.json` is
  read-only. Paths via `BASKETVISION_EVENTS_PATH`, `…_REVIEWS_PATH`,
  `…_CLIPS_DIR`, `…_DEBUG_DIR`; clip/debug manifests are used only if built
  from the same `events.json`.

## Verification — 2026-10-13

- `ruff check`: PASS. `pytest`: 233 passed (4 review I/O tests: roundtrip,
  upsert replaces, additions, removal, predictions unchanged, effective view,
  refusal for another `events.json` version, validation; 3 AppTest tests:
  saving a correction leaves `events.json` byte-identical, adding a missing
  shot, refusal of stale reviews; the synthetic chain test now renders the
  debug video (600 frames) and checks that ANCHOR frames are within 0.15 s of
  the anchor).
- Real run: `artifacts/exports/task_019_debug/debug_segment_01.mp4` (1,996
  frames, 1280 px wide, 42 s to render). Frames checked: 18.9 s ball in
  flight with trail; 19.517 s anchor of ev_0001 (green border, ball
  interpolated at the rim, rules MADE 0.88); 36.58 s cand_0003 NOT_A_SHOT;
  44.15 s anchor of ev_0002 (red border, rules MISSED 0.69).
- The app opens on the real run without exceptions, lists ev_0001/ev_0002,
  and for ev_0002 shows the reasons, the debug-missed clip and the debug
  video; nothing is written until "Salva revisione".

## Next: the whole 2:55 video

The hoop ROI is manual per scene (TASK 010) and currently covers 4–64 s
only; the full video needs hoop keyframes for 0–175 s first (a Claude draft
to be corrected by the user, as for segment_01). The other stages run on any
segment; the full video can be processed as one 175 s range.

## Status

COMPLETED — approved by the user on 2026-10-13 ("ho verificato l'artifact e funziona").
