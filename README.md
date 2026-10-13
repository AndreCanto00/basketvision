# BasketVision AI

BasketVision is a local, offline-first proof of concept for detecting auditable
basketball events and eventually exporting reviewable clips. The normative
requirements and task boundaries live in
[`BasketVision_AI_MVP_Spec.md`](BasketVision_AI_MVP_Spec.md).

## Current scope

Tasks 001–006 are complete and approved; TASK 007 was closed by the user's
choice of the official RF-DETR Medium detector, TASK 008 (model registry,
adapter, and verified weight cache) is approved, and TASK 009 (label-free ball
benchmark) is approved, TASK 010 (per-scene hoop ROI) is approved, and
TASK 011 (hoop propagation) is approved, and TASK 012 (ball tracking) is
approved, TASK 013 (shot candidates) is implemented and reviewed, and TASK 014 (shot
classification rules) is approved, TASK 015 (event fusion) is
approved, TASK 016 (metrics and matching)
is approved, TASK 017 (clip generator) is
approved, TASK 018 (montage) is approved, TASK 019 (debug overlay and review UI) is approved, and the TASK 020 decision
report awaits the user's decision. The
repository provides metadata inspection, PTS-aware JPEG sampling, contact
sheets, validated atomic segment storage, precise or stream-copy segment
extraction, source-time event annotation, and offline RF-DETR detection of
`sports ball` and `person` on sampled frames, manual per-scene hoop ROIs and
their frame-by-frame propagation, and camera-compensated ball tracking, and
recall-oriented shot candidate windows classified by explicit rules as made,
missed, uncertain or not a shot, fused into a validated `events.json` and evaluated against the annotations, and
individual event clips, a highlights montage, a debug overlay video and a
review app. It has not yet been run on the whole video.

## Requirements

- macOS on Apple Silicon is the target development environment.
- Python 3.11 or newer (the repository selects Python 3.11 through
  `.python-version`).
- A recent [`uv`](https://docs.astral.sh/uv/) release (the lockfile was created
  and verified with uv 0.9.4).
- FFmpeg/`ffprobe` available on `PATH` for video metadata inspection; `ffmpeg`
  is also used by the synthetic integration test.

Streamlit and Pydantic are installed for TASK 004. TASK 008 adds PyYAML,
certifi, and `rfdetr==1.11.2`, which brings PyTorch (MPS on Apple Silicon, CPU
fallback). The model weights (~405 MB) are not part of the install: fetch them
once with `models fetch` (see below). OpenCV and Roboflow Inference are not
used.

## Setup and verification

From the repository root:

```bash
uv sync --locked
uv run basketvision --help
uv run pytest -q
```

`uv sync --locked` creates a local `.venv` and installs the project plus its
locked development dependencies. Generated environments, inputs, model caches,
and run artifacts are excluded by `.gitignore`.

## CLI

```bash
uv run basketvision --help
uv run basketvision --version
uv run basketvision video inspect data/raw/game.mp4 --out artifacts/runs/probe/
uv run basketvision video frames data/raw/game.mp4 --every-sec 30 \
  --out artifacts/runs/frames/
uv run basketvision video extract data/raw/game.mp4 \
  --segments data/annotations/segments.json --out data/segments/
uv run streamlit run apps/annotation_app.py
uv run basketvision models list
uv run basketvision models fetch rfdetr_medium_coco --accept-license
uv run basketvision models predict \
  --frames-manifest artifacts/runs/frames/frames_manifest.json \
  --roi 115,109,2089,1220 \
  --out artifacts/runs/detections/
uv run basketvision models benchmark --out artifacts/benchmarks/task_009/
uv run streamlit run apps/hoop_roi_app.py
uv run basketvision hoop render --segment segment_01 \
  --out artifacts/runs/hoop_check/segment_01.mp4
uv run basketvision hoop track --segment segment_01 \
  --out artifacts/runs/hoop_track/segment_01/
uv run basketvision ball detect --segment segment_01 \
  --out artifacts/runs/ball_detect/segment_01/
uv run basketvision ball track \
  --detections artifacts/runs/ball_detect/segment_01/segment_detections.json \
  --out artifacts/runs/ball_track/segment_01/
uv run basketvision shots candidates \
  --hoop-track artifacts/runs/hoop_track/segment_01/hoop_track.json \
  --ball-tracks artifacts/runs/ball_track/segment_01/ball_tracks.json \
  --out artifacts/runs/shot_candidates/segment_01/
uv run basketvision shots classify \
  --candidates artifacts/runs/shot_candidates/segment_01/candidates.json \
  --hoop-track artifacts/runs/hoop_track/segment_01/hoop_track.json \
  --ball-tracks artifacts/runs/ball_track/segment_01/ball_tracks.json \
  --out artifacts/runs/shots/segment_01/
uv run basketvision events fuse \
  --shots artifacts/runs/shots/segment_01/shots.json \
  --out artifacts/runs/events/run_001/
uv run basketvision evaluate --pred artifacts/runs/events/run_001/events.json \
  --gt data/annotations/ground_truth.json \
  --out artifacts/runs/events/run_001/evaluation.json
uv run basketvision export clips --events artifacts/runs/events/run_001/events.json \
  --out artifacts/exports/run_001_clips/
uv run basketvision export montage --events artifacts/runs/events/run_001/events.json \
  --out artifacts/exports/run_001_montage/
uv run basketvision export debug-video --events artifacts/runs/events/run_001/events.json \
  --out artifacts/exports/run_001_debug/
BASKETVISION_EVENTS_PATH=artifacts/runs/events/run_001/events.json \
  uv run streamlit run apps/review_app.py
```

The inspect command validates the local MP4, calculates its SHA-256, and writes
`video_report.json`. The frames command selects observed frames by PTS, writes
full-size JPEGs and `frames_manifest.json`, and builds a labeled contact sheet.
These commands refuse to overwrite existing outputs. `video extract` defaults
to precise H.264 re-encoding for decoded-frame-accurate boundaries. Its optional
`--mode stream-copy` avoids re-encoding but is explicitly keyframe-limited.
`models fetch` downloads approved weights over HTTPS only, after explicit
license acceptance, verifies size/MD5/SHA-256, and records `provenance.json`
under the gitignored `models/cache/`. `models predict` re-verifies the pinned
SHA-256, runs fully offline on MPS (or CPU), and writes `detections.json` plus
overlay JPEGs; `--roi X1,Y1,X2,Y2` restricts inference to the game picture
(D015) while boxes stay in full-frame coordinates. The detector and its
approved operating point (704×1248 input, floor 0.3, confident ≥0.5) are set
in `configs/models.yaml`. Other commands will be introduced only by their
corresponding approved tasks. `models benchmark` (config
`configs/benchmark.yaml`) compares crop/input-size variants of the detector
without ball labels and writes a report, overlay MP4s, and crop sheets.
`apps/hoop_roi_app.py` records the hoop rectangle per scene (or "not visible")
with explicit validity intervals in `data/annotations/hoop_rois.json`;
`hoop render` draws them over a segment for visual review. `hoop track`
(config `configs/hoop_tracking.yaml`) propagates the keyframes to every native
frame by template matching and writes `hoop_track.json`, a report, a timeline
PNG and an overlay MP4; unreliable frames stay `unknown` with a reason.
`ball detect` runs the detector and a camera-motion estimate on every frame of
a segment (default detector: the basketball RF-DETR v13, D030; COCO setup in
`configs/ball_tracking_coco.yaml`); `ball track` (config
`configs/ball_tracking.yaml`) links the ball
detections into tracks, interpolates only short flagged gaps, separates static
false positives, and writes `ball_tracks.json`, a label-free report, a
timeline PNG and an overlay MP4.
`shots candidates` (config `configs/shot_candidates.yaml`) finds time windows
where the ball is near, approaching, or lost next to the rim, without deciding
made or missed, and writes `candidates.json`, a report with coverage of the
annotated shots, a timeline PNG and one review clip per candidate.
`shots classify` (config `configs/shot_rules.yaml`) applies explicit rules on
observed ball positions — above the rim, crossing through or outside the rim,
bounce, exit over the net — and writes `shots.json` with a decision, reason
codes and a declared heuristic score per candidate, a report and debug clips.
`events fuse` (config `configs/event_fusion.yaml`) turns one or more
`shots.json` into a validated `events.json`: observed timestamps only (others
`null`), a declared anchor, evidence boxes, provenance with SHA-256,
de-duplication and clip windows; discarded candidates go to a separate file.
`evaluate` (config `configs/evaluation.yaml`) matches predicted and annotated
events 1:1 within a tolerance and writes precision/recall/F1, FP per minute,
time errors and a confusion summary to `evaluation.json` and `evaluation.md`.
`export clips` (config `configs/clips.yaml`) writes one frame-accurate H.264
clip per made event to `made/`, uncertain ones to `review/` (missed only with
`--include-missed`), checks each with ffprobe and lists them in
`clips_manifest.json`. `export montage` (config `configs/montage.yaml`) joins
the made windows chronologically into `highlights.mp4`, merging overlaps, with
a source ↔ output time map in `montage_manifest.json` (an explicit empty
manifest when there is no made event). `export debug-video` renders every
frame of each segment with the hoop, the ball (observed vs interpolated), the
rule decision and the event anchor. `apps/review_app.py` lists the events,
plays their clip and debug video, and saves corrections and missing shots to
`reviewed_events.json` without modifying `events.json`.

The Streamlit app reads the existing metadata/contact sheet, keeps video loading
opt-in, and atomically writes `data/annotations/segments.json`. Standard mode
requires three non-overlapping 2–5 minute segments. For the current 2:55 source,
the user approved an explicit short-video pilot mode requiring one 1–5 minute
segment. This pilot cannot support comparison across difficulty classes or
claims of generalization.

After segment extraction, the same app annotates `made`, `missed`, and
`uncertain` shots into `data/annotations/ground_truth.json`. Unknown release or
rim-crossing timestamps remain blank/JSON `null`. The segment player and its
scrubbable timeline are always visible. Annotation fields accept the local time
shown by the player and convert it to source time automatically. A numeric
cursor, ±0.1 s / approximate 30 fps stepping, and an opt-in FFmpeg frame preview
support timestamp refinement. The required event anchor is presented as the
"momento principale" and selected automatically from an observed passage through
the basket; otherwise the annotator declares a visible reference near the rim
and explains it in the notes. The release remains a separate timestamp.
Every annotation and segment completion action is saved atomically, with JSON
import/export.

## Project records

- [`ARCHITECTURE.md`](ARCHITECTURE.md): current architecture and boundaries.
- [`DECISIONS.md`](DECISIONS.md): accepted technical decisions.
- [`PROGRESS.md`](PROGRESS.md): task-by-task implementation status.
- [`docs/DATA_CONTRACTS.md`](docs/DATA_CONTRACTS.md): implemented JSON contract.
- [`docs/DEPENDENCY_LICENSES.md`](docs/DEPENDENCY_LICENSES.md): dependency and
  system-tool license record.
- [`docs/MODEL_LICENSES.md`](docs/MODEL_LICENSES.md): active RF-DETR Medium
  record (D012) and the TASK 007 inventory.
- [`docs/TASKS/001-project-bootstrap.md`](docs/TASKS/001-project-bootstrap.md):
  TASK 001 implementation record and acceptance evidence.
- [`docs/TASKS/002-video-inspect.md`](docs/TASKS/002-video-inspect.md): TASK 002
  implementation record and acceptance evidence.
- [`docs/TASKS/003-frame-sampler.md`](docs/TASKS/003-frame-sampler.md): TASK 003
  implementation record and acceptance evidence.
- [`docs/TASKS/004-segment-selector.md`](docs/TASKS/004-segment-selector.md):
  TASK 004 implementation and approved pilot-selection record.
- [`docs/TASKS/005-segment-extraction.md`](docs/TASKS/005-segment-extraction.md):
  TASK 005 implementation and extraction evidence.
- [`docs/TASKS/006-ground-truth-annotation.md`](docs/TASKS/006-ground-truth-annotation.md):
  TASK 006 implementation record and manual-annotation checkpoint.
- [`docs/TASKS/007-model-inventory.md`](docs/TASKS/007-model-inventory.md): TASK
  007 research record and per-asset approval gate.
- [`docs/TASKS/008-model-registry.md`](docs/TASKS/008-model-registry.md): TASK
  008 registry/adapter/cache record and full-source smoke run.
- [`docs/TASKS/009-ball-benchmark.md`](docs/TASKS/009-ball-benchmark.md): TASK
  009 label-free ball benchmark, results and recommendation.
- [`docs/TASKS/010-hoop-roi.md`](docs/TASKS/010-hoop-roi.md): TASK 010 hoop
  ROI annotation tool and check video.
- [`docs/TASKS/011-hoop-propagation.md`](docs/TASKS/011-hoop-propagation.md):
  TASK 011 hoop propagation, drift checks and results.
- [`docs/TASKS/012-ball-tracking.md`](docs/TASKS/012-ball-tracking.md): TASK
  012 ball tracking, gap handling and results.
- [`docs/TASKS/013-shot-candidates.md`](docs/TASKS/013-shot-candidates.md):
  TASK 013 candidate shot windows and results.
- [`docs/TASKS/014-shot-rules.md`](docs/TASKS/014-shot-rules.md): TASK 014
  made/missed rules, scores and results.
- [`docs/TASKS/015-event-fusion.md`](docs/TASKS/015-event-fusion.md): TASK 015
  `events.json` schema, fusion and results.
- [`docs/TASKS/016-metrics-matching.md`](docs/TASKS/016-metrics-matching.md):
  TASK 016 matching strategy, metrics and baseline.
- [`docs/TASKS/017-clip-generator.md`](docs/TASKS/017-clip-generator.md): TASK
  017 clip export, checks and results.
- [`docs/TASKS/018-montage-generator.md`](docs/TASKS/018-montage-generator.md):
  TASK 018 highlights montage and results.
- [`docs/TASKS/019-review-ui.md`](docs/TASKS/019-review-ui.md): TASK 019 debug
  overlay video and review app.
- [`docs/TASKS/020-decision-report.md`](docs/TASKS/020-decision-report.md):
  TASK 020 comparative report, options A–E and recommendation (decision gate).
