# TASK 015 — Event fusion, schema and de-duplication

## Authorization and scope

Approved by the user on 2026-10-13 together with the approval of TASK 014
("procedi"). Produce a validated `events.json` (spec §4) from the classified
candidates: available timestamps only, declared anchors, provenance, temporal
filter, de-duplication, ordering; team, player and points stay `null`.

## Implementation (D021)

- `events/schema.py`: Pydantic contract (`EventsManifest`, `Event`,
  `Evidence`, `Provenance`, `Clip`, `RunInfo`). It rejects:
  - an uncertain event without a readable `review_reason`, or a review
    reason on a decided event;
  - an `observed_rim_crossing` anchor not equal to `rim_crossing_sec`;
  - a rim crossing on a missed shot; release after rim crossing;
  - a clip not containing the anchor; non-null team/player/points; a
    calibrated-probability flag; unordered or duplicate events; times past
    the end of the source video; evidence boxes not matching their frames.
- `events/fusion.py` (pure) and `configs/event_fusion.yaml`:
  - anchor: observed crossing through the rim (= `rim_crossing_sec`), else the
    closest **observed** approach, else the candidate's closest approach
    (possibly interpolated), always declared in `anchor_type`;
  - `shot_release_sec` is `null`: no stage observes the release;
  - drafts whose anchor is outside their segment are discarded;
  - same-hoop drafts within 2 s are merged (decided over uncertain, then
    score, then earlier); conflicting decided duplicates become `uncertain`
    with a review reason;
  - ordered by anchor, IDs `ev_0001`…, clip [anchor − 8 s, anchor + 4 s]
    clipped to the video.
- `events/fusion_run.py`, `basketvision events fuse --shots FILE [--shots
  FILE …] --out DIR`: verifies the chain shots → candidates → hoop/ball tracks
  by SHA-256 and the source video; evidence = observed ball boxes within
  ±1 s of the anchor with the hoop box of the same frame, the ball-tracks file
  and SHA-256, and the debug clip; provenance = detector model (key, variant,
  revision, weights SHA-256, device) and every stage file with SHA-256. Writes
  `events.json` (validated before writing), `discarded_candidates.json`,
  `config_snapshot.yaml`, `report.md`.
- TASK 014 output change (approved task, additive): `rim_crossing_sec` there
  was renamed `rim_height_crossing_sec`, because for a missed shot it is the
  crossing of the rim *height* outside the rim; added
  `closest_observed_sec` / `closest_observed_distance_widths`.

## Verification — 2026-10-13

- `ruff check`: PASS. `pytest`: 205 passed (23 schema/fusion unit tests:
  null team/player/points, inconsistent events rejected, missing timestamps
  with declared anchor, evidence consistency, manifest order/IDs/duration,
  ordering and clip clipping, double event across segments, decided over
  uncertain, conflicting duplicates, different hoops / far apart kept,
  anchor outside segment, VFR times copied exactly, anchor preference, review
  reasons; 1 CLI test candidates → classify → fuse including the SHA-256
  refusal after an upstream change).
- Real `segment_01` (`artifacts/runs/task_015_events/`), re-validated after
  writing:

| Event | Status | Anchor (s) | Anchor type | Rim crossing | Score | Clip (s) |
|---|---|---:|---|---:|---:|---|
| ev_0001 | made | 19.520 | observed_rim_crossing | 19.520 | 0.88 | 11.52–23.52 |
| ev_0002 | missed | 44.150 | closest_observed_rim_approach | null | 0.69 | 36.15–48.15 |

  `shot_release_sec` null for both; 64 and 46 observed evidence frames;
  cand_0002/0003/0005 in `discarded_candidates.json` as `not_a_shot`. The
  user's annotations (made: release 18, rim 19; missed: release 42, anchor
  44, whole seconds) are consistent with the anchors; formal matching is
  TASK 016.

## Known limitations

- No release detection: `shot_release_sec` is always null for now.
- The missed shot's anchor is the closest observed approach (rim contact
  ≈ 44.15 s), not an observed crossing; declared as such.
- De-duplication is exercised by tests only: one segment, no overlaps.

## Status

IMPLEMENTED — awaiting the user's review of `events.json` / `report.md` and
approval.
