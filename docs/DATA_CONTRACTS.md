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

## `ground_truth.json` — schema version 1.0

Implemented by TASK 006 and written atomically by the Streamlit application.
The top level contains:

- `schema_version`: `"1.0"`;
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
- `observability`: `evaluable` or `not_evaluable`.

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
