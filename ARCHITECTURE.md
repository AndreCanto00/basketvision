# Architecture

## End-to-end pipeline (TASK 022)

```text
basketvision run --out RUN            (basketvision.pipeline.run_pipeline)
  01_hoop_track    tracking.hoop_track_run      manual keyframes -> rim box per frame
  02_ball_detect   tracking.segment_detect      detector adapter (registry) + camera motion
  03_ball_track    tracking.ball_track_run      tracks, gaps, static false positives
  04_identity_features  players.identity_track_run  colour + numbers per detection *
  05_player_identities  players.identity_track_run  tracking with colour, ReID and number (D040, D045) *
  06_candidates    events.shot_candidates_run   windows with the ball near the rim
  07_shots         events.shot_rules_run        made / missed / uncertain / not a shot
  08_shooters      players.shooter_run          holder of the ball's ascent (D042) *
  09_events        events.fusion_run            validated events.json (1.1 with shooters)
  10_evaluation    evaluation.run               only with a ground truth
  11_clips         export.clips
  12_montage       export.montage
  13_debug         export.debug_video
  * only with --enrolment and --player-list (TASK 030)
  pipeline.json    stages ran / reused, inputs, outputs
```

Each stage writes a new directory and refuses to overwrite it; downstream
stages verify their inputs by SHA-256. The pipeline reuses a stage whose
result file exists and moves an incomplete stage directory aside before
recomputing it (per-stage resume, D031). Detectors are built through
`models.registry` from `configs/models.yaml`; `models fetch` acquires and
verifies weights (HTTPS for RF-DETR COCO, `inference-models` for the Roboflow
package, D032).

## Implemented scope through TASK 010

The implemented system is deliberately limited to the bootstrap layer:

```text
console script `basketvision`
        -> basketvision.cli.main
        -> `video inspect`
        -> input validation
        -> ffprobe subprocess (metadata only)
        -> SHA-256 streaming checksum
        -> exclusive `video_report.json` write

console script `basketvision`
        -> `video frames`
        -> ffprobe decoded-frame PTS timeline
        -> first observed frame at/after each target
        -> FFmpeg full-size JPEG extraction
        -> Pillow timestamp labels/contact sheet
        -> `frames_manifest.json`

Streamlit `apps/annotation_app.py`
        -> cached TASK 002/003 artifacts
        -> opt-in local video player
        -> explicit standard / short-video-pilot policy
        -> Pydantic segment validation
        -> atomic `segments.json` replacement
        -> extracted-segment/source validation
        -> always-visible scrubbable player + local-time numeric cursor
        -> local-to-source conversion + opt-in FFmpeg frame preview
        -> Pydantic ground-truth validation
        -> atomic `ground_truth.json` autosave and import/export

console script `basketvision`
        -> `video extract`
        -> validate source identity + complete segment manifest
        -> precise H.264 re-encode (default) or keyframe-limited stream copy
        -> probe and verify each extracted MP4
        -> local/media-PTS/source time mapping
        -> atomic output directory + `segments_manifest.json`

console script `basketvision`
        -> `models list | fetch | predict`
        -> `configs/models.yaml` (Pydantic, fail-fast)
        -> verified cache `models/cache/<key>/<revision>/` (SHA-256 per load)
        -> registry (lazy import) -> RF-DETR adapter (MPS, CPU fallback)
        -> DetectorAdapter.predict(frame, roi?) on TASK 003 sampled frames
        -> atomic `detections.json` + overlays

console script `basketvision`
        -> `models benchmark` (`configs/benchmark.yaml`)
        -> PTS timeline -> streamed RGB frames (one FFmpeg decode per pass)
        -> every variant (ROI crop / input shape) per frame
        -> label-free analysis (bands, multi-ball, static, shot windows)
        -> overlay MP4s, crop sheets, `benchmark.json`, Markdown report

Streamlit `apps/hoop_roi_app.py`
        -> accurate-seek source frame + coordinate grid + zoom
        -> Pydantic hoop ROI intervals (visible/side/box | not_visible)
        -> atomic `hoop_rois.json`; outside intervals = unknown

console script `basketvision`
        -> `hoop render` -> PTS-mapped segment frames -> ROI overlay MP4
        -> `hoop track` (`configs/hoop_tracking.yaml`)
        -> segment frames -> grayscale content picture (half resolution)
        -> NCC passes from every keyframe (forward/backward, drift guard,
           reacquisition) -> per-frame annotated/propagated/not_visible/unknown
        -> leave-one-out keyframe check
        -> `hoop_track.json`, report, timeline PNG, overlay MP4

console script `basketvision`
        -> `ball detect` (`configs/ball_tracking.yaml`)
        -> segment frames (one decode) -> RF-DETR (D015) + phase-correlation
           camera shift -> `segment_detections.json`
        -> `ball track` -> camera-compensated linking, confidence-gated gap
           bridging, flagged interpolation, noise/static/ball classes
        -> `ball_tracks.json`, report, timeline PNG, overlay MP4

console script `basketvision`
        -> `shots candidates` (`configs/shot_candidates.yaml`)
        -> hoop track ⨝ ball tracks per frame -> ball offset in rim widths
        -> near / approach / lost-found triggers -> de-duplicated,
           non-overlapping windows with evidence and uncertainty flags
        -> `candidates.json`, report, timeline PNG, per-candidate clips

console script `basketvision`
        -> `shots classify` (`configs/shot_rules.yaml`)
        -> per candidate: observed ball only -> above rim? rim zone?
           last downward crossing / bounce / exit over the net
        -> made | missed | uncertain | not_a_shot + reasons + heuristic score
        -> `shots.json`, report, debug clips

console script `basketvision`
        -> `events fuse` (`configs/event_fusion.yaml`)
        -> verify shots → candidates → tracks by SHA-256
        -> declared anchors, evidence, provenance, segment filter,
           same-hoop de-duplication, ordering, clip windows
        -> validated `events.json`, `discarded_candidates.json`, report

console script `basketvision`
        -> `evaluate` (`configs/evaluation.yaml`)
        -> complete segments only -> optimal 1:1 matching on anchors
        -> made TP/FP/FN, P/R/F1, FP/min, time error, confusion
        -> `evaluation.json`, `evaluation.md`

console script `basketvision`
        -> `export clips` (`configs/clips.yaml`)
        -> per made / uncertain (/ missed opt-in) event: accurate seek +
           H.264 (+ AAC) re-encode of its clip window -> ffprobe checks
        -> `made/`, `review/`, `debug_missed/`, `clips_manifest.json`

console script `basketvision`
        -> `export montage` (`configs/montage.yaml`)
        -> made windows merged -> one seeked input per piece -> concat ->
           single H.264 (+ AAC) encode -> duration / codec / drift checks
        -> `highlights.mp4`, `montage_manifest.json` (or an explicit empty one)

console script `basketvision`
        -> `export debug-video` -> verified chain per segment -> every frame
           with hoop, ball (observed / interpolated), static tracks, rule
           decision and event anchor -> `debug_<segment>.mp4`

Streamlit `apps/review_app.py`
        -> events table, clip + debug video per event
        -> corrections and added shots -> `reviewed_events.json`
           (bound to `events.json` by SHA-256; predictions read-only)
```

The package uses a `src/` layout so imports in tests resolve from the installed
project rather than accidentally from the repository root. `uv` owns dependency
resolution, the environment, and the lockfile. Unit tests live separately under
`tests/unit/`.

## Repository boundaries

- `src/basketvision/` contains importable application code.
- `tests/unit/` contains fast tests without video, network, or model assets.
- `tests/integration/` creates a temporary synthetic MP4 and verifies the
  installed metadata flow with local FFmpeg/ffprobe.
- `docs/history/tasks/` contains records for tasks that have actually been executed.
- `data/raw/` holds user-provided media and `artifacts/runs/` holds generated
  reports; both remain gitignored, as does `models/cache/` (verified weights).
- `configs/` holds versioned configuration (`models.yaml`, `benchmark.yaml`,
  `hoop_tracking.yaml`, `ball_tracking.yaml`, `shot_candidates.yaml`, `shot_rules.yaml`,
  `event_fusion.yaml`, `evaluation.yaml`, `clips.yaml`, `montage.yaml`).
- Shared helpers live in `basketvision.utils`; every expected failure derives
  from `basketvision.errors.BasketVisionError`.

## Deferred architecture

The whole 2:55 pilot video runs as one segment (TASK 021, D031). Chunked
processing with overlap for longer games, resume inside a stage, automatic rim
localisation, release-time estimation and team/player identification (D027; contracts
only, D033) are not implemented.

## Runtime constraints

The target is Python 3.11+ on Apple Silicon. Future compute code must support MPS
when compatible and a documented CPU fallback; the bootstrap has no compute
framework dependency and makes no CUDA assumption. TASK 002 invokes system
`ffprobe` through an argument-list subprocess, captures structured JSON, and
never derives timestamps from frame indices. TASK 003 decodes the video in
display order, selects by the probed PTS timeline, and writes through a temporary
directory before atomically publishing the output directory.

TASK 004 reads existing lightweight artifacts on rerun. It does not invoke
ffprobe, FFmpeg, or full-video decoding during form interaction. Segment files
are schema-validated and published with a same-directory temporary file plus
`os.replace`. Standard selection remains three 120–300 second segments, one per
difficulty. The user-approved short-video pilot is a separate manifest mode
with exactly one 60–300 second segment and cannot be interpreted as a
three-class evaluation.

TASK 005 validates the input bytes against the selected source ID and refuses
incomplete manifests or existing output directories. Precise mode uses FFmpeg
with accurate input seeking and H.264/AAC re-encoding, preserves original pixel
dimensions, and enforces output-duration error within 0.1 seconds. Stream-copy
mode is opt-in and records that its boundaries are keyframe-limited. Because an
MP4 video stream may begin at a nonzero PTS after encoding, the extraction
manifest stores both normalized local time and `media_pts_origin_sec` instead of
assuming that container PTS starts at zero.

TASK 006 keeps every annotation timestamp on the original source timeline and
links it to a selected segment. Nullable release/crossing fields remain `null`;
only `anchor_sec` is required. Ground truth snapshots the approved segments and
is rejected if source identity, duration, selection mode, or segment definitions
change. Atomic writes protect every event/review action. Completion is an
explicit human assertion per segment and additionally requires every stored
event to be marked reviewed.

TASK 007 adds documentation only. Following the user's routing decision, it
selects versioned Universe RF-DETR NAS model
`basketball-player-detection-3-ycjdo/18` as the single detector for `ball`,
players, `rim`, referees, and its remaining basketball classes. YOLO is excluded
because C1 already exposes the required ball class. Official Apache-2.0
`RFDETRSmall` is an inactive contingency, not a planned second model. C1 remains
behind its terms/download approval gate. No inference adapter, framework
dependency, credential, weight, cache, or model output exists yet.

The deferred primary runtime is local `inference-models`: provider metadata
must confirm a native Core ML package before it is selected, with CPU as the
fallback. The initial authenticated fetch may retrieve model metadata/files
only; video and frames stay local. Even though the domain model exposes `rim`,
manual per-scene hoop
initialization, later propagation, and explicit reinitialization remain
normative until its real-video reliability is measured.

TASK 008 replaces the C1 plan with the user-selected official `RFDETRMedium`
COCO checkpoint (D012). Model code is behind `DetectorAdapter`; adapters
receive RGB `uint8` frames (optionally an ROI crop) and return boxes already
mapped to full-frame integer pixels. The registry imports adapter modules only
when a model is built, so the CLI and model-free tests never import torch.
Weights reach the adapter only from the verified project cache; the cached
filename is chosen so that rfdetr cannot trigger its own download (D013). The
adapter warms up on MPS and rebuilds on CPU if an MPS operation fails; the
device actually used is recorded in each run. COCO provides no hoop class, so
the manual per-scene hoop ROI remains the only hoop source.

TASK 009 adds `video/decode.py`, which streams exactly the requested frames
(PTS timeline + balanced FFmpeg select expression) as RGB arrays without
writing images, and `models/benchmark.py` + `models/analysis.py`. Benchmark
variants reuse the same verified weights and differ only in ROI and model input
shape. Analysis functions are pure and label-free; they never report precision
or recall.

TASK 010 adds `annotation/hoop.py` (interval contract, lookup, coverage,
atomic storage), `annotation/hoop_render.py`, and `video/overlay.py` (shared
debug-MP4 writer). Hoop ROIs are human annotations on the source timeline;
time without an interval is unknown so later stages can never treat a missing
hoop as a located one (D016).

TASK 011 adds the `tracking` package: `tracking/hoop_propagation.py` (pure
propagation over in-memory working images, testable on synthetic frames) and
`tracking/hoop_track_run.py` (decode, summary, leave-one-out, outputs). The
tracker never edits `hoop_rois.json`; its per-frame output is a derived
artifact, and an unreliable frame is `unknown` with a reason (D017). The whole
segment's working images are held in memory (~0.55 MB per frame at
half resolution, ≈1 GB for 60 s at 33 fps).

TASK 012 adds `tracking/camera_motion.py`, `tracking/segment_detect.py`,
`tracking/ball_config.py`, `tracking/ball_tracker.py` (pure) and
`tracking/ball_track_run.py`. Detection and tracking are separate commands so
the expensive model pass is cached and tracking can be re-tuned in seconds;
missing ball time is never filled beyond the configured short gaps (D018).

TASK 013 adds the `events` package: `events/shot_candidates.py` (pure) and
`events/shot_candidates_run.py`. Candidates are recall-oriented and carry
evidence; nothing is filtered or labelled made/missed (D019).

TASK 014 adds `events/shot_rules.py` (pure rules) and
`events/shot_rules_run.py`, which checks that the candidates were computed from
the same track files (SHA-256) and reuses the TASK 013 clip renderer (D020).

TASK 015 adds `events/schema.py` (the `events.json` contract), `events/fusion.py`
(pure anchoring, filtering, de-duplication) and `events/fusion_run.py`
(D021).

TASK 016 adds the `evaluation` package: `evaluation/metrics.py` (pure
matching and metrics) and `evaluation/run.py` (D022).

TASK 017 adds the `export` package with `export/clips.py` (D023); TASK 018
adds `export/montage.py` (D025) and `video/sampling.read_presentation_times`
(frame times from packets, no decoding). TASK 019 adds
`export/debug_video.py`, the `review` package and `apps/review_app.py` (D026).

TASK 023 (teams/players extension, D033) adds `annotation/roster.py` (roster
contract and storage) and the roster section of `apps/annotation_app.py`, and
versions two contracts: ground truth 1.1 (shooter fields) and `events.json`
1.1 (`shooter`). Both schemas read 1.0 and 1.1 and write 1.0 files back
without the new keys, so existing files and their SHA-256 bindings are
unchanged; the pipeline still writes `events.json` 1.0.

TASK 024 adds the `players` package: `players/probe.py` (pure frame selection
and label-free statistics) and `players/probe_run.py` (one decode for the
detector, one for the crops, contact sheets, report), behind
`basketvision players probe`. The detector is the cached v13 built with a
per-run class override (D034); nothing in the ball pipeline changes.

TASK 025 adds `annotation/teams.py` (crop labels and shooter drafts:
contracts, storage, roster checks), `players/crops.py` (crop sampling from a
probe, `players sample-crops`), `apps/team_crops_app.py` and the shooter
fields of the annotation app. Drafts and human labels are separate fields
or files, so a draft never becomes ground truth without a review (D035).

TASK 026 adds `players/tracking.py` (pure: duplicate suppression, camera
offsets, ByteTrack per window through `trackers`, label-free summaries)
and `players/tracking_run.py` (`players track`: reads the probe, one decode
for camera motion, one for the overlay video). `supervision` is imported
lazily, only when tracking runs (D036).

D038 changes the approach: identity comes from team + jersey number, the
trackers give fragments. TASK 028 adds `annotation/numbers.py` (number crop
labels), `players/numbers.py` (pure: EasyOCR recognizer wrapper with
SHA-256 check, normalization, temporal vote, scoring) and
`players/numbers_run.py` (`players read-numbers`: one decode of the crop
frames and of the track frames around them), plus
`apps/number_crops_app.py`. `easyocr` is imported lazily, only when reading.

TASK 027 (revised) adds `sampling.all_frames` to the probe, a whole-video
mode to `players track`, and `players/identity.py` (pure: Hellinger
vectors, seeded k-means, nearest cluster with an ambiguity ratio,
player-list proposal per jersey) with `players/identity_run.py`
(`players enrol`: one decode of every tracked frame for torso histograms
and number readings, then clusters and the proposal). The identity step is
`players/identity_assign.py` (`players identify`: team per fragment, new
numbers, cuts, conflicts, crop and shooter checks, overlay video) with the
contracts `annotation/player_list.py` and `annotation/identity_labels.py`
and `apps/identity_crops_app.py`.

D040 puts the number in the tracking loop: `players/identity_tracker.py`
(pure: clear readings, the per-track `IdentityState` that confirms and
switches identities every few frames, `IdentityTracker`, a subclass of the
appearance tracker with number and team gates and re-linking by number) and
`players/identity_track_run.py` (`players identity-features`: one decode
for colour, number readings and camera offsets of every detection;
`players track-identities`: tracking, new players confirmed by tracks, and
the crop and shooter checks of `identity_assign`; `tracked_points.json`).
D045 adds `players/reid.py`: an embedding per detection from the encoder pinned
in `configs/models.yaml`, used as the appearance cost behind the colour gate.
TASK 029 adds `players/shooter.py` (pure: ball ascent, holding frames,
decision, track identity at a time) and `players/shooter_run.py`
(`players attribute-shooters`: shots + ball tracks + tracked points →
`shooters.json`, report and evidence sheet).

