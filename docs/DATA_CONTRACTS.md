# Data contracts

## `video_report.json` — schema version 1.0

Implemented by TASK 002 and written by:

```bash
uv run basketvision video inspect INPUT.mp4 --out OUTPUT_DIRECTORY
```

The destination is `OUTPUT_DIRECTORY/video_report.json`. An existing report is
never overwritten silently.

### Top-level fields

- `schema_version`: currently `"1.0"`.
- `source_video`: source identity, requested path, SHA-256, byte size, and
  duration in seconds.
- `probe`: ffprobe provenance plus normalized format, video, and audio metadata.

`source_video.id` is the first 16 hexadecimal characters of the complete
SHA-256. It is stable for identical bytes within the project but is not a
replacement for the full checksum.

### Video stream

The first video stream contains codec/profile, pixel and coded dimensions,
frame count when provided, rotation when provided, and both `r_frame_rate`
(nominal) and `avg_frame_rate` (average). Each rate is represented as:

```json
{"raw": "30000/1001", "numerator": 30000, "denominator": 1001, "value": 29.97002997002997}
```

Timing contains ffprobe's `time_base`, `start_pts`, `start_time_sec`,
`duration_ts`, and `duration_sec`. Missing source metadata is JSON `null`; it is
not fabricated. Consumers must use real PTS/time values when available and must
not derive source timestamps from nominal frame rate.

### Audio streams

`has_audio` is true when at least one audio stream exists. `audio_streams` is a
list containing codec, sample format/rate, channels/layout, bit rate, and the
same timing field conventions. A silent source uses `false` and an empty list.

### Validation

Inspection fails with a non-zero CLI exit for a missing/non-file input, a
non-`.mp4` name, a non-MP4 or unreadable container, a missing/unknown video
codec, invalid dimensions or duration, missing ffprobe, timeout, malformed
ffprobe JSON, or an existing destination report.

## `frames_manifest.json` — schema version 1.0

Implemented by TASK 003 and written alongside sampled JPEGs and
`contact_sheet.jpg` by:

```bash
uv run basketvision video frames INPUT.mp4 --every-sec N --out OUTPUT_DIRECTORY
```

`source_video` repeats the TASK 002 identity and adds the selected video stream's
start time and time base. `sampling` records the interval, output count, and the
fixed `first_frame_at_or_after_target` selection policy.

Each `frames` entry contains:

- stable frame ID and relative JPEG path;
- decoded-frame index, used for extraction but not timestamp calculation;
- requested `target_time_sec` and observed `source_time_sec`;
- `selection_offset_sec = source_time_sec - target_time_sec`;
- raw `pts`, absolute `pts_time_sec`, and stream `time_base`;
- source pixel width and height.

Times are seconds relative to the canonical MP4 start and are non-negative.
Missing PTS is represented by `null`, never invented. `contact_sheet` records its
relative path, grid dimensions, and that visible labels use `source_time_sec`.
The entire output directory must not already exist and is published only after
all files are successfully generated.

## `segments.json` — schema version 1.1

Implemented by TASK 004 and written atomically to
`data/annotations/segments.json` by the Streamlit UI.

Top-level fields:

- `schema_version`: `"1.1"`;
- `selection_mode`: `"standard"` or `"short_video_pilot"`;
- `source_video`: source `id`, local `path`, and `duration_sec` copied from the
  validated TASK 002 report;
- `segments`: zero to three progressively saved selections.

Each segment contains `id`, `start_sec`, `end_sec`, `difficulty`, and `notes`.
Times are finite, non-negative seconds relative to the original MP4. In
`standard` mode duration is inclusive between 120 and 300 seconds. In
`short_video_pilot` mode it is inclusive between 60 and 300 seconds. IDs match
`^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$`. Difficulties are `easy`, `medium`, or `hard`
and may each occur at most once. Segments must remain inside source bounds and
must not overlap; touching boundaries are allowed.

A standard manifest is complete only when it contains exactly one segment for
each difficulty. A short-video pilot manifest accepts exactly one segment and
is complete when that segment exists. Pilot evidence does not support
difficulty-class comparison or claims of generalization. Writes use a
same-directory temporary file, flush/fsync, and atomic replacement. An existing
manifest for a different source ID or duration is rejected rather than silently
reused.

## `segments_manifest.json` — schema version 1.0

Implemented by TASK 005 and written beside the extracted MP4 files by:

```bash
uv run basketvision video extract INPUT.mp4 \
  --segments data/annotations/segments.json --out OUTPUT_DIRECTORY
```

The manifest records the inspected source identity, the selection-manifest
path/hash/schema/mode, FFmpeg version, extraction mode, concrete codec/settings,
and one record per segment. Each record preserves difficulty and notes plus
requested source start, end, and duration.

`output` contains relative MP4 path, SHA-256, byte size, measured duration and
error, actual media PTS start, codec, dimensions, and audio presence.
`extraction.boundary_accuracy` is `frame_accurate_reencode` in default precise
mode or `keyframe_limited_stream_copy` in stream-copy mode. Only precise mode
enforces the documented absolute duration tolerance of 0.1 seconds.

### Time conversion

Times selected in `segments.json` remain relative to the original source. For a
segment whose `source_origin_sec` is `S`:

```text
source_time_sec = local_time_sec + S
local_time_sec  = source_time_sec - S
```

Local time is normalized to start at zero. Container media PTS can start at a
nonzero value `P`; therefore the manifest also records:

```text
local_time_sec  = media_pts_sec - P
source_time_sec = media_pts_sec - P + S
```

The output directory must not already exist. All clips are created in a staging
directory, probed and validated, then the complete directory is published with
an atomic rename.

## `ground_truth.json` — schema versions 1.0 and 1.1

Implemented by TASK 006 and written atomically by the Streamlit application;
version 1.1 (TASK 023, D033) adds the shooter fields below. The top level
contains:

- `schema_version`: `"1.0"` or `"1.1"` (new files are created as 1.1);
- `selection_mode`: copied from the approved segment manifest;
- `source_video`: source ID, path, and duration;
- `segments`: an exact snapshot of the approved segment definitions;
- `annotations`: zero or more shot/event annotations;
- `segment_reviews`: explicit human completion state for each segment.

Each annotation contains:

- stable `event_id` and referenced `segment_id`;
- `label`: `made`, `missed`, or `uncertain`;
- nullable `shot_release_sec` and `rim_crossing_sec`;
- required `anchor_sec` (shown in the UI as the automatically selected
  "momento principale");
- `annotator`, `notes`, `reviewed`, and `observability`;
- `observability`: `evaluable` or `not_evaluable`;
- schema 1.1 only:
  - `shooter_reviewed` (default `false`): whether the annotator has looked for
    the shooter of this shot;
  - `shooter_team_id`: a `team_id` of the roster, or `null`;
  - `shooter_jersey_number`: jersey number as text (`^[0-9]{1,2}$`, so `"0"`
    and `"00"` differ), or `null`.

  With `shooter_reviewed: false` both values must be `null` (not annotated
  yet). With `true`, a `null` value means "not observable". The values must
  come from the video, never from the scoreboard; `team_id` is checked
  against `roster.json` by `RosterManifest.check_shooter` where both files
  are used (the ground-truth file does not embed the roster).

All event times are finite seconds relative to the original source MP4 and must
lie inside the referenced segment. When both optional event times exist,
release cannot occur after rim crossing. Unknown timestamps remain JSON `null`;
the UI never substitutes the anchor for an unobserved timestamp. The UI selects
the anchor from the observed passage of the ball through the basket. When that
passage is unknown (including missed shots), the annotator provides a visible
reference near the rim and explains it in the notes; the release remains a
separate timestamp. `uncertain`
annotations require explanatory notes. A `not_evaluable` annotation must also
be `uncertain` and explain why.

The UI may accept local segment times for usability. Before validation and
storage it applies `source_time_sec = local_time_sec + segment.start_sec`; the
JSON contract itself always remains source-relative.

Each segment review contains `segment_id`, `reviewer`, `completed`, and `notes`.
The manifest is complete only when every selected segment has a completed human
review and every stored annotation is individually reviewed. This completion
flag is an annotator assertion that all visible shots were covered; it is not
inferred from event counts.

Loading or importing rejects a different source ID/duration, selection mode, or
segment snapshot. Saves and imports use a same-directory temporary file,
flush/fsync, and atomic replacement.

**Compatibility.** A 1.0 file loads unchanged and is saved back as 1.0 without
the shooter keys (byte-identical to the format readers before 1.1 accept). A
1.0 manifest refuses `shooter_reviewed: true`; `GroundTruthManifest.upgraded()`
declares it 1.1 first. Versions other than 1.0 and 1.1 are rejected.

## `roster.json` — schema version 1.0

Implemented by TASK 023 (`basketvision.annotation.roster`), edited in the
"Roster delle squadre" section of `apps/annotation_app.py`, stored at
`data/annotations/roster.json` (gitignored; path override
`BASKETVISION_ROSTER_PATH`). The roster is the only source of team IDs,
numbers and names for later stages.

- `schema_version`: `"1.0"`;
- `source_video`: `{id, path, duration_sec}`; loading for another video is
  refused;
- `teams[]`: at most two, sorted by `team_id`; unique IDs and unique names
  (case-insensitive):
  - `team_id`: `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` (e.g. `home`, `away`);
  - `name`: non-empty text;
  - `jersey_colors`: non-empty free-text description of the jersey colours;
  - `players[]` (optional): `{number, name}`, `number` as text
    `^[0-9]{1,2}$`, unique per team; `name` optional (`null`);
- `annotator`.

The roster is complete when both teams exist; players stay optional. A
player ID is `<team_id>#<number>` and exists only when both are known.
`check_shooter(team_id, jersey_number, player_name)` accepts a number that
the team does not list (lists may be partial) but requires the team to exist
and any name to match the roster entry for that team and number. Writes are
atomic like the other annotation files.

## `configs/models.yaml` — schema version 1.0

Implemented by TASK 008 and validated by `basketvision.config.ModelsConfig`
(Pydantic, unknown keys rejected, failure is a non-zero CLI exit).

- `active_detector`: key of the model used when `--model` is omitted.
- `cache_dir`: weight cache root (gitignored `models/cache`).
- `models.<key>`:
  - `adapter` (`rfdetr`), `variant` (for example `RFDETRMedium`), `revision`,
    `package`.
  - `approved` plus `approval: {decision: DNNN, date}`; unapproved models can
    be neither fetched nor loaded.
  - `license: {code, weights, commercial_use: permitted|restricted|unknown,
    notes}`.
  - `weights: {filename, url (https only), md5, sha256, size_bytes}`. Loading
    requires a pinned `sha256`; `md5` is the publisher's value.
  - `inference: {device_priority: [mps|cpu, ...], min_detection_confidence,
    confident_detection_confidence?, classes, input_shape?}`. CUDA is not an
    accepted device. `confident_detection_confidence` must not be below the
    floor; `input_shape` is the model input `[height, width]`.

- `encoders.<key>` (optional, D045): appearance encoders with the same approval,
  license and weights fields, plus `variant` (architecture) and
  `device_priority`.

Switching models means editing `active_detector` (or passing `--model`); no
code change is required.

## `provenance.json` — weight cache record

Written next to the weights at
`models/cache/<key>/<revision>/provenance.json` by `models fetch`: model key,
variant, revision, package, URL, filename, size, MD5, SHA-256, license,
approval, and UTC fetch time.

## `detections.json` — schema version 1.0

Written by:

```bash
uv run basketvision models predict \
  --frames-manifest RUN/frames_manifest.json --out NEW_DIRECTORY
```

- `run`: `id` (output directory name), `created_at_utc`.
- `model`: provenance — key, adapter, variant, revision, package, weights
  filename and SHA-256, **actual** device used, threshold, kept classes.
- `thresholds`: `min_detection_confidence`, `confident_detection_confidence`
  (or `null`), and `score_is_calibrated_probability: false`.
- `roi`: the inference crop `{x1, y1, x2, y2}` or `null`.
- `input`: frames-manifest path and SHA-256, its `source_video`, `sampling`.
- `bbox_convention`: integer pixel `[x1, y1, x2, y2]`, top-left origin, in the
  full source frame (ROI inference is mapped back before storage).
- `resources`: `peak_rss_bytes`, `mps_driver_allocated_bytes` (or `null`).
- `summary`: frame count; per class the detection count, frames with at least
  one detection, max/median `detection_confidence` (or `null`); latency
  mean/p50/p95/max in ms (model call incl. pre/post-processing, excluding JPEG
  decode); wall time; throughput.
- `frames[]`: `frame_id`, `frame_path`, `source_time_sec` and `pts_time_sec`
  copied from the TASK 003 manifest, frame size, `latency_ms`,
  `detections[]` (`class_id`, `class_name`, `detection_confidence`,
  `bbox_xyxy`), and `overlay_path` when overlays are written.

`detection_confidence` is the model score after the recorded floor; it is not
a calibrated probability, a track quality, or an event score. The directory is
built in a staging folder and published atomically; existing output is never
overwritten.

## `configs/benchmark.yaml` and `benchmark.json` — schema version 1.0

Implemented by TASK 009 (`basketvision models benchmark`).

The YAML (validated, unknown keys rejected) names the source video, ground
truth, models config, `content_roi`, the coverage interval, the dense segment,
the CPU-latency subset, an optional benchmark-only `min_detection_confidence`, overlay width, every analysis threshold, and the
variants (`name`, optional `model`, `roi: content|null`, `input_shape`).

`benchmark.json` records the config and its SHA-256, source identity, ground
truth SHA-256, frame counts and native fps, wall time, peak RSS, the shot
windows derived from ground truth, a `metrics_disclaimer`, and per variant:
model provenance (including `input_shape` and device), MPS and CPU latency
summaries, and for the coverage and dense passes: confidence bands,
multi-ball excess, static clusters, and (dense) per-event shot-window coverage
at native and emulated rates. `detections_by_variant.json` holds every ball
box per frame (`decode_index`, `source_time_sec`, `balls`, `person_count`,
`latency_ms`). All values are label-free proxies, not precision/recall.

## `hoop_rois.json` — schema version 1.0

Implemented by TASK 010 (`apps/hoop_roi_app.py`), stored at
`data/annotations/hoop_rois.json` (gitignored).

- `source_video`: `{id, path, duration_sec}`; must match the video report.
- `frame_width_px`, `frame_height_px`: source frame size; must match.
- `entries[]`:
  - `id` (`hoop_0001`, …), `keyframe_sec` (time of the observed frame),
    `valid_from_sec` ≤ `keyframe_sec` ≤ `valid_to_sec` (half-open interval
    `[from, to)`, positive length, within the source duration);
  - `status`: `visible` or `not_visible`;
  - `side`: `left` | `right` (required when visible, otherwise `null`);
  - `box`: `{x1, y1, x2, y2}` integer source pixels, x2/y2 exclusive, at least
    8 px each side, inside the frame (required when visible, forbidden when
    not visible);
  - `annotator`, `notes`.
- Entries never overlap. Any time not covered by an entry means the hoop
  position is **unknown**.

## `hoop_track.json` — schema version 1.0

Written by TASK 011 (`basketvision hoop track`) into a new output directory
under `artifacts/runs/` (gitignored), together with `report.md`,
`timeline.png` and, unless `--no-video`, `hoop_track.mp4`.

- `config_path`, `config`: the full `configs/hoop_tracking.yaml` used.
- `inputs`: `source_video`, `hoop_rois_path`, `hoop_rois_sha256`.
- `segment`: `{id, start_sec, end_sec}`.
- `frames[]`, one per native decoded frame of the segment, in time order:
  - `decode_index`, `source_time_sec` (PTS timeline);
  - `status`: `annotated` (the keyframe frame; the human box) | `propagated`
    | `not_visible` (inside a manual not-visible interval) | `unknown`;
  - `side`, `box` (`{x1, y1, x2, y2}` source pixels, x2/y2 exclusive) only for
    `annotated` / `propagated`; `null` otherwise — an unknown frame never has
    a box;
  - `score` (running template NCC) and `anchor_score` (keyframe template NCC
    at the same spot), `anchor_id` (keyframe entry the box comes from, or the
    not-visible entry), `reacquired`;
  - `reason` for `unknown`: `no_anchor`, `low_score`, `drift`,
    `implausible_jump`, `out_of_view`, `lost`, `conflict`;
  - `manual_entry_id`, `offset_from_manual_px`: the TASK 010 interval covering
    this time and the centre distance between the tracked box and its constant
    box.
- `summary`: frames/seconds per status (seconds are sums of frame durations),
  manual coverage for comparison, newly boxed seconds, manual-visible seconds
  that became unknown, unknown seconds by reason, reacquisitions, score and
  offset quantiles, `unknown_spans[]`.
- `leave_one_out`: each keyframe hidden in turn, its frame re-propagated from
  the neighbours; centre error (px) and IoU against the keyframe box. The
  keyframes are human-accepted, not independent ground truth.

## `segment_detections.json` — schema version 1.0

Written by `basketvision ball detect` (TASK 012) under `artifacts/runs/`.

- `model`, `thresholds` (as in `detections.json`), `roi` (content ROI),
  `bbox_convention` (source-pixel xyxy).
- `input`: `source_video` (with `frame_width_px`, `frame_height_px`),
  `segments_path`, `segments_sha256`; `segment`: `{id, start_sec, end_sec}`.
- `camera_motion`: method, downscale, convention.
- `frames[]`, every native frame of the segment in decode order:
  `decode_index`, `source_time_sec`, `latency_ms`, `camera_shift_px`
  (`[dx, dy]` content displacement from the previous frame, source px; `null`
  for the first frame), `camera_response` (phase-correlation peak),
  `detections[]` (`class_id`, `class_name`, `detection_confidence`,
  `bbox_xyxy`).
- `summary`, `resources` as in `detections.json`.

## `ball_tracks.json` — schema version 1.0

Written by `basketvision ball track` (TASK 012) together with `report.md`,
`timeline.png` and, unless `--no-video`, `ball_tracks.mp4`.

- `config` (the `tracking` section used), `config_path`, `inputs`
  (`detections_path`, `detections_sha256`, `ground_truth_path`,
  `source_video`, `model`), `segment`.
- `camera_offsets_px[]`: cumulative content offset per frame (compensation).
- `tracks[]`: `track_id`, `class` (`ball` | `static` | `noise`), `start_sec`,
  `end_sec`, `observations`, `interpolated`, `confidence_sum`,
  `confidence_mean`, `rejected_jumps`, `duration_sec`,
  `median_speed_px_per_sec`, `p90_speed_px_per_sec` (camera-compensated),
  `points[]` (`position`, `decode_index`, `source_time_sec`, `status`
  `observed` | `interpolated`, `box` source-pixel xyxy floats, `confidence` —
  `null` for interpolated points).
- `frames[]`, one per native frame: `decode_index`, `source_time_sec`,
  `camera_reliable`, `status` (`observed` | `interpolated` | `missing`),
  `track_id`, `box`, `confidence`, `competing_tracks` (other `ball` tracks
  present). A `missing` frame has no box.
- `summary`: seconds by status, competing seconds, track counts, static
  tracks, longest missing spans, shot windows from the ground truth
  (label-free coverage only).

## `candidates.json` — schema version 1.0

Written by `basketvision shots candidates` (TASK 013) with `report.md`,
`timeline.png` and `clips/cand_NNNN.mp4` (unless `--no-clips`).

- `config`, `config_path`; `inputs` (hoop track, ball tracks and ground truth
  paths with SHA-256, `source_video`); `segment`.
- `summary`: `candidates`, `uncertain_candidates`, `candidate_seconds`,
  `segment_seconds`, `unmeasurable_seconds` (no ball box or no hoop box).
- `ground_truth_match`: per annotated event the covering candidates
  (overlap with [release, rim crossing or anchor] ± `tolerance_sec`),
  `events_covered`, `candidates_matching_an_event`,
  `candidates_without_event`.
- `candidates[]`, time-ordered and non-overlapping: `candidate_id`
  (`cand_0001`, …), `start_sec`, `end_sec`, `first_trigger_sec`,
  `last_trigger_sec`, `triggers` (counts of `near_rim`,
  `approach_from_above`, `lost_near_rim`, `found_near_rim`),
  `closest_approach_sec`, `closest_distance_widths`, `ball_above_rim_sec`,
  `ball_below_rim_sec`, `ball_seconds` / `hoop_seconds` by status,
  `hoop_side`, `ball_tracks`, `uncertain`, `uncertain_reasons`
  (`ball_missing`, `hoop_unknown`), `clip`.
- `frames[]`: `decode_index`, `source_time_sec`, `offset_widths` (`[dx, dy]`
  ball minus rim point in rim widths, dy down; `null` when not measurable),
  `triggers`.
- No candidate carries a made/missed label.

## `shots.json` — schema version 1.0

Written by `basketvision shots classify` (TASK 014) with `report.md` and
`clips/cand_NNNN.mp4` (unless `--no-clips`).

- `config`, `config_path`, `score_definition`; `inputs` (candidates, hoop
  track, ball tracks, ground truth paths with SHA-256, `source_video`);
  `segment`; `ground_truth_match` (as in `candidates.json`).
- `summary`: `candidates`, `decisions` (counts), `decided`, `agreeing`,
  `uncertain`, `events_without_candidate`.
- `shots[]`, one per candidate: `candidate_id`, `start_sec`, `end_sec`,
  `hoop_side`, `decision` (`made` | `missed` | `uncertain` | `not_a_shot`),
  `reasons[]`, `score` and `score_components` (`coverage`, `margin`,
  `agreement`; `null` unless made/missed), `observed_frames`,
  `first_above_rim_sec`, `highest_dy_widths`, `zone_entry_sec`,
  `closest_observed_sec`, `closest_observed_distance_widths`,
  `rim_height_crossing_sec` (last downward crossing of the rim height, through
  or outside the rim — see `crossing_dx_widths`), `crossing_dx_widths`,
  `exit_below_sec`,
  `exit_max_dx_widths`, `bounce_rise_widths`, `bounce_top_sec`, `expected`
  (annotated label or `no_annotated_shot`), `agrees` (`null` when uncertain),
  `clip`.
- No team or points are assigned.

## `events.json` — schema versions 1.0 and 1.1

Written by `basketvision events fuse` (TASK 015), validated by
`basketvision.events.schema.EventsManifest`; with `discarded_candidates.json`,
`config_snapshot.yaml` and `report.md`. The fusion stage writes 1.0, or
1.1 with `--shooters` (`players attribute-shooters`, TASK 030; `run` with the
player stages): the shooter of each event's candidate (`method`
`ball_ascent_holder (D042)`, `track_id`, team and number when known, one
evidence frame with the player box, provenance of `shooters.json` and
`tracked_points.json`, scores null), null when the attribution is null.
`shooters.json` must have been computed from the fused `shots.json`
(SHA-256). The report adds a shooter column and the made baskets per
shooter team (counts, not points).

- `source_video`: `{id, path, duration_sec}`.
- `run`: `id` (output directory name), `created_at_utc`, `config_snapshot`,
  `inputs[]` (`path`, `sha256` of every shots, candidates and track file).
- `events[]`, ordered by `anchor_sec`, IDs `ev_0001`…:
  - `status`: `made` | `missed` | `uncertain` (`not_a_shot` is never an
    event); `segment_id`, `candidate_id`, `merged_candidate_ids`;
  - `shot_release_sec`, `rim_crossing_sec`: seconds from the start of the
    source, `null` unless observed (rim crossing only through the rim; never
    for `missed`);
  - `anchor_sec` and `anchor_type`: `observed_rim_crossing` (equals
    `rim_crossing_sec`) | `closest_observed_rim_approach` |
    `candidate_closest_approach` (may rely on an interpolated position);
  - `team_id`, `player_id`: `null` in 1.0; in 1.1 they mirror `shooter`
    (`shooter.team_id` and `<team_id>#<jersey_number>`, both `null` without a
    shooter); `points`: always `null`;
  - `event_score` (heuristic in [0, 1] or `null`),
    `score_is_calibrated_probability`: always `false`; `reasons[]`;
  - `evidence[]`: `kind` `ball_rim_trajectory`, `start_sec`, `end_sec`,
    `frame_refs[]` (`decode_index`, `source_time_sec`), `ball_boxes_xyxy[]`
    (observed only), `rim_boxes_xyxy[]` (or `null`), `ball_tracks_file`,
    `ball_tracks_sha256`, `debug_clip`;
  - `provenance[]`: `stage`, `file`, `sha256`, and for the detector
    `model_key`, `variant`, `revision`, `weights_sha256`, `device`;
  - `clip`: `{start_sec, end_sec}` = [anchor − `clip_pre_sec`, anchor +
    `clip_post_sec`] (5 s / 2 s, D024) clipped to the video, containing the
    anchor;
  - `review_reason`: readable text, required for and only for `uncertain`;
  - `shooter` (1.1 only; `null` when not attributed): `track_id` (player
    track in `player_tracks.json`, ≥ 1, or `null`), `team_id` (roster),
    `jersey_number` (text), `player_name` (only from the roster, needs team
    and number), `method` (non-empty name of the attribution method),
    heuristic scores `attribution_score`, `team_score`, `jersey_score` in
    [0, 1] or `null` (a score needs the value it scores),
    `score_is_calibrated_probability: false`, `evidence_frames[]` (at least
    one: `decode_index`, `source_time_sec`, `player_box_xyxy` source pixels),
    `provenance[]` (as above, at least one). A shooter needs at least a
    track, a team or a number; otherwise it is `null`.
- **Compatibility:** 1.0 files load unchanged and are written back without
  the `shooter` key (byte-identical, so `reviewed_events.json` bindings by
  SHA-256 stay valid); a 1.0 manifest refuses shooters and non-null
  team/player.
- `discarded_candidates.json`: `discarded[]` with `candidate_id`,
  `segment_id`, `reason` (`not_a_shot` | `anchor_outside_segment`) and the
  rule reasons.

## `evaluation.json` — schema version 1.0

Written by `basketvision evaluate` (TASK 016) with `evaluation.md` next to it.

- `config` (`match_tolerance_sec`), `inputs` (prediction and ground-truth
  paths with SHA-256, prediction run ID, source video ID),
  `matching_strategy` (text), `time_reference`.
- `result`:
  - `evaluated_segments`, `not_evaluated_segments`,
    `predictions_outside_evaluated_segments`;
  - `made`: `annotated_made`, `predicted_made`, `tp`, `fp`, `fn`,
    `precision` / `recall` / `f1` / `fp_per_minute` as
    `{value, explanation}` (`value` null when undefined),
    `evaluated_minutes`, `ignored_predictions`, `time_error_sec`
    (`n`, `mean_signed`, `mean_absolute`, `median_absolute`,
    `max_absolute`, `explanation`), `matches`, `false_positives`,
    `false_negatives` (all with timestamps);
  - `per_segment[]` and `per_difficulty` (`easy`/`medium`/`hard`, with
    `segments` and an explanation when empty), same made fields;
  - `confusion`: `table` (annotated `made`/`missed`/`uncertain`/
    `not_evaluable`/`none` × predicted `made`/`missed`/`uncertain`/`none`)
    and `rows` with timestamps.

## `clips_manifest.json` — schema version 1.0

Written by `basketvision export clips` (TASK 017) at the root of the output
directory, with `README.md` and the clips in `made/`, `review/` and (opt-in)
`debug_missed/`.

- `events_path`, `events_sha256`, `events_run_id`; `source_video` (`id`,
  `path`, `duration_sec`, `width_px`, `height_px`, `has_audio`); `config`,
  `config_path`; `ffmpeg_version`; `include_missed`.
- `clips[]`: `event_id`, `status`, `kind` (`individual`), `path` (relative),
  `sha256`, `source_start_sec`, `source_end_sec`, `first_frame_source_sec`
  (source time = first frame + clip time), `anchor_sec`, `anchor_type`,
  `anchor_offset_in_clip_sec`, `overlaps_with[]`, `probe` (duration, codecs,
  size, stream durations), `checks` (`duration_error_sec`,
  `audio_video_drift_sec`), `encode_sec`.
- `not_exported[]`: `event_id`, `status`, `reason`.

## `montage_manifest.json` — schema version 1.0

Written by `basketvision export montage` (TASK 018) with `README.md` and, when
there is at least one made event, `highlights.mp4`.

- `status`: `generated` | `empty` (no made event; no MP4 is written).
- `events_path`, `events_sha256`, `events_run_id`; `config`, `config_path`,
  `encoding`; `excluded_events[]` (`event_id`, `status`).
- When generated: `source_video` (with size and `has_audio`),
  `ffmpeg_version`, `pieces[]` (`event_ids`, `source_start_sec`,
  `source_end_sec`, `first_frame_source_sec`, `frames`, `duration_sec`,
  `output_start_sec`, `output_end_sec`; source time = first frame + (output
  time − output start)), `output` (`path`, `sha256`, `probe`,
  `duration_error_sec`, `audio_video_drift_sec`).

## `reviewed_events.json` — schema versions 1.0 and 1.1

Written by `apps/review_app.py` (TASK 019), next to `events.json` by default.
New files are 1.1 (TASK 030); 1.0 files load unchanged.

- `events_path`, `events_sha256` (must equal the current `events.json`, or
  the file is refused), `events_run_id`.
- `reviews[]`, one per key:
  - correction: `event_id`, `original_status`, `reviewed_status`
    (`made` | `missed` | `uncertain` | `not_a_shot`), `anchor_sec` (only if
    corrected), `note`, `reviewer`, `reviewed_at_utc`;
  - addition: `added_id` (`add_0001`…), `reviewed_status` (not
    `not_a_shot`), `anchor_sec` (required), `note`, `reviewer`,
    `reviewed_at_utc`;
  - 1.1, both kinds: `shooter_reviewed` (default false) and, only with it,
    `shooter_team_id` and `shooter_number` (each nullable: unknown), which
    replace the predicted shooter in the reviewed view.

## `debug_manifest.json` — schema version 1.0

Written by `basketvision export debug-video` (TASK 019) with one
`debug_<segment_id>.mp4` per segment.

- `events_path`, `events_sha256`, `events_run_id`, `legend`.
- `videos[]`: `segment`, `path`, `frames`, `first_frame_source_sec`,
  `nominal_fps` (source time is printed on every frame).

## `player_probe.json` — schema version 1.0

Written by `basketvision players probe` (TASK 024, `configs/player_probe.yaml`)
with `report.md`, `players.jpg`, `numbers.jpg` and `numbers_by_shot.jpg` in a
new directory. Label-free: no field is precision, recall or reading accuracy.

- `disclaimer`, `config_path`, `config`, `model` (provenance as in
  `detections.json`, with the probe's classes and floor),
  `score_is_calibrated_probability: false`, `inputs` (source video with frame
  size, ground-truth path and SHA-256), `bbox_convention`.
- `frames`: `total`, `whole_video_1fps` (first frame at/after each second),
  `shot_windows` (every frame of [release − 2 s, anchor + 1 s] per annotated
  shot, release replaced by the anchor when null); a frame can be in both.
- `latency_ms` (`mean`, `p50`, `p95`, `max`), `wall_sec`, `resources`.
- `summary.<set>` for both sets: `frames`, `count_confidence`, `per_class`
  (boxes above the floor, counted boxes, frames, confidence bands and
  quantiles, counted box height/width quantiles), `players_per_frame` and
  `referees_per_frame` (quantiles + histogram; players = every `player*`
  class), `numbers` (count, frames, height/width quantiles, share at least N
  px high, boxes inside a player box by intersection-over-smaller, player
  boxes containing a number). Quantiles are min/p10/p50/p90/max by nearest
  rank; empty sets give `null`.
- `shot_windows[]`: per annotated shot the window, frames, players p50 and
  number statistics.
- `contact_sheets`: the crops of each sheet (time, class, confidence, box).
- `frame_records[]`: `decode_index`, `source_time_sec`, `sets`,
  `shot_event_id`, `latency_ms`, `detections[]`.

## `team_crop_labels.json` — schema version 1.0

Created by `basketvision players sample-crops` (TASK 025) from a
`player_probe.json`, with the crop images in the directory named after the
file (`data/annotations/team_crop_labels/`, gitignored); edited in
`apps/team_crops_app.py`. Implemented by `basketvision.annotation.teams`.

- `source_video`; `sampling`: probe path and SHA-256, method, classes
  (`player*`, `referee`), `min_confidence` (0.3), crops per probe set (half
  from the 1 fps sample, half from the shot windows, evenly spaced in time),
  crop margin.
- `crops[]`: `crop_id` (`crop_NNNN`), `image` (relative path), `decode_index`,
  `source_time_sec`, `sample_set`, `box_xyxy` (source px), `detector_class`,
  `detection_confidence`; `draft_label` + `draft_annotator` (both or
  neither; Claude's visual draft, D035); `label`, `annotator`, `reviewed`
  (the human label; set only together, when reviewed). The draft is never
  overwritten by a review.
- Labels: a roster `team_id`, `referee`, `other` (bench, staff, public, not a
  person) or `not_evaluable` (blurred, occluded, two teams in one box). The
  label describes the main person of the box. Roster team IDs must not clash
  with these names; `check_against_roster` lists unknown labels.
- `review`: `reviewer`, `completed`, `notes`; `completed` requires every crop
  reviewed. The file is ground truth only when complete.

## `number_crop_labels.json` — schema version 1.0

Created by `basketvision players sample-number-crops` (TASK 028, D038) from
a `player_probe.json`, crops in `data/annotations/number_crop_labels/`
(gitignored); edited in `apps/number_crops_app.py`. Implemented by
`basketvision.annotation.numbers`; same structure and review rules as
`team_crop_labels.json`, with:

- `sampling.classes` = `["number"]`, margin 0.3 (the jersey around the box);
- `crop_id` `num_NNNN`, `detector_class` always `number`;
- labels: the digits as printed (`^[0-9]{1,2}$`, e.g. `"0"`, `"22"`),
  `illegible` (a number, not readable with certainty) or `not_number`.
  Claude's drafts are by eye, without OCR.

## `number_reading.json` — schema version 1.1

Written by `basketvision players read-numbers` (TASK 028) with `report.md`
and `errors.jpg`. Records the config (recognizer, weights SHA-256, variants,
operating thresholds, jersey brightness rule, set modes, vote), inputs with
SHA-256 (labels, probe, optional tracks), label counts per jersey, the
oracle closed set (`oracle_numbers_by_jersey`), timing, a `summary` per
variant × set mode, `best`, and `metrics[variant][set_mode]`:
`operating`, `operating_without_detector_filter`,
`sweep_without_detector_filter`, `by_jersey`, `by_box_height_px`,
`by_detection_confidence_without_detector_filter`, `by_sample_set` (each:
legible, correct, wrong, abstained, precision = correct / read, coverage =
read / legible, accuracy = correct / legible, false readings on illegible /
not-number crops), `confusions`, and `temporal` (single vs vote on
shot-window crops lying in a track). `crops[]` keeps each crop's label,
jersey, readings (text, confidence, raw) and temporal vote (track ID,
number boxes, voted number per variant and set mode, reading counts).
Version 1.0 (first round) had one result block per variant, open set only,
and a plain majority vote.

## Whole-video detections and fragments (TASK 027)

- `player_probe.json` with `config.sampling.all_frames: true` has every
  frame in the set `all_frames` (frames also keep `whole_video_1fps` /
  `shot_windows` membership); `frames.all_frames` counts them.
- `player_tracks.json` from `players track --whole-video` has one window
  `whole_video` (label `all`) and every track's `event_id` is
  `whole_video`.

## `fragments.json` and `enrolment.json` — schema version 1.0

Written by `basketvision players enrol` (TASK 027) with `report.md`,
`clusters.jpg`, `numbers.jpg`.

- `fragments.json`: config, number reading config, inputs with SHA-256
  (probe, tracks); `fragments[]`: `track_id`, `start_sec`, `end_sec`,
  `points`, `majority_class`, `histogram` (mean torso HSV histogram,
  8×4×4, or null) and `readings[]` (`decode_index`, `source_time_sec`,
  number `box`, `detection_confidence`, `text` (1-2 digits or null),
  `ocr_confidence`, `jersey` light/dark of the ring around the box).
- `enrolment.json`: config, `fragments_sha256`, enrolment span, counts,
  team `centroids` (Hellinger space), `cluster_of` (track ID → cluster or
  null: referee or ambiguous), `clusters[]` (sizes, torso median V/S,
  number-box jerseys), `referee_fragments`, `numbers_by_jersey` (per
  jersey: number, fragments voting it, readings, fragment IDs,
  `proposed`). A proposal, not ground truth: the user confirms the list.

## `player_list.json` — schema version 1.0

The user's confirmation of a `players enrol` proposal
(`annotation/player_list.py`, gitignored under `data/annotations/`):
`source_video`, `enrolment_path` + `enrolment_sha256`,
`enrolment_span_sec`, two `teams` (`team_id`, `cluster`, `jersey`
light/dark, `numbers`), `new_players` policy (`add_when_consistent`),
`confirmed_by`, `confirmed_on`, `notes`.

## `identity_crop_labels.json` — schema version 1.0

`players sample-identity-crops` (TASK 027): the team-crop contract with
`crop_id` `idc_NNNN`, `sample_set` `all_frames`, and labels
`<team_id>#<number>`, `<team_id>#?` (number not visible in the crop),
`referee`, `other`, `not_evaluable` (`annotation/identity_labels.py`).

## `identities.json` — schema version 1.0

`players identify` (TASK 027) with `report.md` and `identities.mp4`:
config, inputs with SHA-256 (enrolment, fragments, tracks, player list),
`listed_numbers`, `new_numbers`, `segments[]` (`track_id`, `start_sec`,
`end_sec`, `team_id` or `referee` or null, `number`, `label`, `support`,
`readings`, `status` identified / no_number / conflict / referee /
no_team), `segment_status`, `point_status` (tracked observations),
`fragments_cut`, `identities` (label, segments, seconds), `crop_check`
(with `--crop-labels`: team and number outcomes, errors, rows) and
`shooter_check` (with `--ground-truth`: identities present around each
annotated release).

`players track-identities` (D040) writes the same `identities.json` shape
(schema 1.0) with `status` confirmed / carried / switch_gap / no_number /
no_team / referee, `fragments_cut` = tracks with a detected switch, plus
`new_number_candidates`, `clear_readings`, `tracks` and `identity_events`.
Its input `features.json` (schema 1.0, `players identity-features`) holds
per frame the kept detections (box, class, confidence, suppressed classes,
`appearance_row` into `appearances.npy`, `embedding_row` into
`embeddings.npy` or null (D045), `number` reading or null) and the
camera offset.

`tracked_points.json` (schema 1.0, `players track-identities`): per track
`track_id`, `referee`, `colour_team`, `spans` (`start_sec`, `end_sec`,
`team_id`, `number`, `end_reason` open / switch / taken, `closed_sec`) and
`points` as arrays in the order of `point_fields` (decode index, time, box,
detector class, confidence, team, number, status).

## `shooters.json` — schema version 1.0

`players attribute-shooters` (TASK 029) with `report.md` and
`shooters.jpg`: config, inputs with SHA-256 (shots, ball tracks, tracked
points), `shots[]` (`candidate_id`, `decision`, `ascent_start_sec`,
`apex_sec`, `reason` most_holding_frames / shot_class_tie_break / ambiguous
/ no_player_holds_the_ball / no_ball_observed, `shooter` and `alternatives`
as holders: track, holding frames, min distance, last holding time and box,
identity, shot classes; `shooter_team_id`, `shooter_number`,
`number_source`, `identity_gap_sec`) and `evaluation` (with
`--ground-truth`: per annotated shot and counts of correct / wrong / null
for team and number).

## `shooter_drafts.json` — schema version 1.0

Claude's draft of the shooter per annotated shot (TASK 025, D035), at
`data/annotations/shooter_drafts.json` (gitignored). Read-only input of the
annotation app, which shows it next to each shot and pre-fills the shooter
fields; only values the user saves with "Tiratore revisionato" reach
`ground_truth.json` 1.1.

- `source_video`, `annotator`, `method`;
- `drafts[]`: `event_id`, `team_id` (roster) or `null`, `jersey_number` or
  `null` (not legible), `evidence_times_sec[]` (frames looked at), `notes`
  (what was seen).

## `player_tracks.json` — schema version 1.0

Written by `basketvision players track` (TASK 026,
`configs/player_tracking.yaml`) with `report.md` and, unless `--no-video`,
`player_tracks.mp4` (the windows one after the other). Label-free.

- `disclaimer`, `config_path`, `config`; `tracker` (`trackers.ByteTrackTracker`,
  installed version, parameters); `inputs` (source video with frame size,
  probe path and SHA-256); `model` (the probe's detector provenance);
  `bbox_convention`; `camera_motion` (method, restarted per window;
  compensated = image − cumulative offset); `camera_offsets_px` per
  `decode_index`.
- `windows[]`: per annotated shot `event_id`, `label`, `start_sec`,
  `end_sec`, `frames`, `camera_unreliable_frames`, track counts (all,
  player, referee by majority vote, short), tracks covering the whole window,
  starts/ends inside the window, mixed-class tracks, tracks per frame and
  track duration quantiles, confident boxes (after duplicate suppression) and
  how many are in a track, `possible_id_switches` (track IDs), duplicate
  frames and pairs. `summary` sums the counts.
- `tracks[]`: `track_id` (int ≥ 1, unique over the file), `event_id`,
  `start_sec`, `end_sec`, `duration_sec`, `observations`, `frames_spanned`,
  `missing_frames`, `longest_gap_frames`, `class_votes` (kept and absorbed
  classes), `majority_class` (`player` | `referee`), `max_jump_box_heights`,
  `max_jump_sec`, `mean_confidence`, `points[]` (`decode_index`,
  `source_time_sec`, `box` source-pixel xyxy of the observed detection,
  `class_name`, `detection_confidence`, `suppressed_classes`).
- Every point is an observed detection: frames where a track has no box are
  absent (no interpolation, no Kalman-predicted boxes). Team, team score and
  number reads per track are added by later tasks (027, 028).

## Draft contracts of the teams/players extension (not implemented)

Recorded in TASK 023 as the agreed shape; each is implemented, with its
Pydantic model and tests, in the task that first writes the file, and may be
refined there with a recorded decision.

- **Shooter corrections in `reviewed_events.json`** (TASK 030): a correction
  may carry `shooter_team_id` and `shooter_jersey_number` (roster-checked,
  `null` = not observable), still bound to `events.json` by SHA-256; the
  predictions are never edited.
