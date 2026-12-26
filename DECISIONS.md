# Decision log

Every technical decision, with its context and consequences. Later entries can
replace earlier ones. The most important:

| Topic | Decisions |
|---|---|
| Detector choice | D012, D029, D030 |
| Rim and ball tracking | D017, D018 |
| Shot candidates and rules | D019, D020 |
| Matching and metrics | D022 |
| Player identity by team and number | D038, D040 |
| Model measured and rejected | D041 |
| Shooter | D042 |
| New trackers and ReID | D044, D045 |

## D001 — Minimal standard-library CLI for bootstrap

- **Status:** Accepted
- **Date:** 2026-10-12
- **Context:** TASK 001 requires an installable `basketvision --help` entrypoint
  and basic logging, while all domain commands belong to later tasks.
- **Decision:** Use `argparse` and `logging` from the Python standard library.
  Expose the console script through PEP 621 project metadata. Do not add a CLI
  framework or domain dependencies during bootstrap.
- **Consequences:** The initial runtime dependency set is empty. Subcommands can
  be added incrementally without committing the project to an external CLI API.

## D002 — `uv`-managed Python 3.11 environment and `src/` packaging

- **Status:** Accepted
- **Date:** 2026-10-12
- **Context:** The normative baseline requires Python 3.11+, `uv`, a lockfile,
  and `src/` packaging.
- **Decision:** Select the Python 3.11 line via `.python-version`, use `uv_build`
  as the build backend, and lock `pytest` as a development dependency.
- **Consequences:** `uv sync --locked` provides a reproducible local environment;
  contributors need `uv` and access to the locked Python packages when they are
  not already cached.

## D003 — ffprobe is the metadata authority

- **Status:** Accepted
- **Date:** 2026-10-12
- **Context:** TASK 002 needs container/stream metadata, including time-base and
  PTS-related fields, without starting frame analysis or adding a media library.
- **Decision:** Invoke the system `ffprobe` executable with a fixed argument list
  and consume its JSON output. Preserve rational frame-rate values in raw,
  numerator, denominator, and floating forms. Preserve unavailable metadata as
  `null`; do not infer timestamps from nominal FPS.
- **Consequences:** FFmpeg/ffprobe is now a system prerequisite. The runtime
  Python dependency set remains empty, and variable-rate evidence stays visible
  to later tasks.

## D004 — Normalize the supplied QuickTime recording by stream-copy remux

- **Status:** Accepted for the TASK 002 local input
- **Date:** 2026-10-12
- **Context:** macOS produced `data/raw/video_raw.mov`, while the normative input
  contract requires an MP4. Its only media stream was already H.264 and MP4
  compatible.
- **Decision:** Create `data/raw/game.mp4` with FFmpeg stream copy (`-c copy`),
  retaining the original MOV and performing no video re-encoding.
- **Consequences:** Encoded frames are not recompressed, but container timing
  metadata can be rescaled by the remux. The inspected MP4 report is therefore
  authoritative for subsequent source-relative timestamps.

## D005 — PTS timeline is authoritative for sampled frames

- **Status:** Accepted
- **Date:** 2026-10-12
- **Context:** The real recording has nominal 60 fps but average 33.736 fps, so
  frame-index arithmetic would produce incorrect source times.
- **Decision:** Probe every decoded frame's `best_effort_timestamp`, normalize it
  by stream start, and select the first observed frame at or after each regular
  source-time target. Store target time, observed time, PTS, time base, decode
  index, and selection offset in the manifest.
- **Consequences:** Sampling is correct for VFR sources and auditable, at the
  cost of one complete ffprobe timeline pass plus one FFmpeg decode pass.

## D006 — Pillow for contact-sheet labels

- **Status:** Accepted
- **Date:** 2026-10-12
- **Context:** The installed FFmpeg 8.1.1 build exposes `tile` but not
  `drawtext`; TASK 003 requires a JPEG contact sheet with timestamp labels.
- **Decision:** Use locked Pillow 12.3.0 only for thumbnail layout, label
  rendering, and final JPEG composition. FFmpeg remains responsible for source
  frame decoding.
- **Consequences:** One small runtime dependency is added. Its installed package
  metadata declares `MIT-CMU`; details are recorded in
  `docs/DEPENDENCY_LICENSES.md`.

## D007 — Multi-rate inference policy; no nominal 60 fps analysis

- **Status:** Accepted by the user
- **Date:** 2026-10-12
- **Context:** The screen recording declares nominal 60 fps but contains 33.51
  observed frames/s in a measured minute. Default `mpdecimate` retained 1661 of
  2011 frames, or 27.68 visually distinct frames/s, as a heuristic estimate.
- **Decision:** Preserve native PTS without CFR conversion. Future coarse
  inference starts at 15 fps; candidate windows may be refined up to the native
  effective cadence, capped at 30 fps. Do not analyse at 60 fps unless a later
  measured benchmark demonstrates added recall. Benchmark 10, 15, and
  30/native fps before fixing the production inference rate.
- **Consequences:** Compute is not spent on screen-capture duplicates, while
  direct rim-crossing evidence can still use higher temporal resolution locally.
  The `mpdecimate` result is an estimate, not proof of the original YouTube FPS.

## D008 — Explicit one-segment mode for the short source

- **Status:** Accepted by the user
- **Date:** 2026-10-12
- **Context:** The available source is 175.181 seconds. It cannot contain three
  non-overlapping segments of even 60 seconds, and no longer recording is
  currently available. The user approved continuing with one valid segment of
  at least one minute.
- **Decision:** Preserve the normative `standard` mode with three 120–300 second
  segments, one per difficulty. Add an explicit `short_video_pilot` manifest
  mode with exactly one 60–300 second segment carrying a user-selected
  difficulty. Use the pilot automatically only when starting a manifest for a
  source shorter than the six-minute minimum for standard mode.
- **Consequences:** The current source can support a limited end-to-end pilot,
  but it provides no easy/medium/hard comparison and no evidence of
  generalization. The selection mode is serialized in schema version 1.1 so
  downstream tasks cannot silently confuse pilot and standard evidence.

## D009 — Precise extraction by default; stream copy remains explicit

- **Status:** Accepted through TASK 005 authorization
- **Date:** 2026-10-12
- **Context:** Stream copy preserves encoded packets but an arbitrary requested
  start may fall between keyframes. Treating such an output as frame-accurate
  would make segment-local event timestamps unreliable.
- **Decision:** Default `video extract` to decoded-frame-accurate H.264
  re-encoding (`libx264`, CRF 18, original dimensions, VFR passthrough) and AAC
  audio when present. Enforce absolute duration error at or below 0.1 seconds.
  Provide opt-in `stream-copy`, but label its boundary accuracy
  `keyframe_limited_stream_copy` and do not apply the precise-duration claim.
  Record normalized local time, source origin, and actual media PTS origin.
- **Consequences:** Default outputs are not bit-for-bit lossless and extraction
  consumes compute, but their boundaries and time conversion are auditable.
  Stream copy remains available when no re-encoding is preferred and keyframe
  limitations are acceptable.

## D010 — Source-time ground truth with explicit human completion

- **Status:** Accepted through TASK 006 authorization
- **Date:** 2026-10-12
- **Context:** Browser video controls are not frame-accurate, optional event
  timestamps must never be invented, and software cannot infer when a human has
  finished reviewing every visible shot.
- **Decision:** Store all ground-truth timestamps relative to the original MP4.
  Keep release and rim-crossing nullable, require an anchor, and require notes
  for `uncertain` or non-evaluable scenes. Treat player seeking as approximate;
  keep the segment player and timeline always visible, accept its local times in
  the annotation form, and convert those values to source time before storage.
  Also provide a numeric cursor, approximate 30 fps stepping consistent with
  D007, and an opt-in FFmpeg-rendered frame. Ground truth becomes complete only
  after every stored event is reviewed and each selected segment has an
  explicit human completion review.
- **Consequences:** Annotation remains auditable without pretending the browser
  player is frame-perfect. A segment may legitimately have zero event records,
  but only a named reviewer can affirm that its review is complete. The current
  one-segment pilot still cannot support three-difficulty conclusions.

## D011 — One domain RF-DETR for every detection; no YOLO

- **Status:** Superseded by D012 on 2026-10-12 (C1 was never acquired)
- **Date:** 2026-10-12
- **Context:** TASK 007 requires at most three pretrained ball candidates with
  separately verified code, weight, data, and access terms. The target is an
  Apple Silicon Mac and the future product may be commercial. After the initial
  inventory, the user selected RF-DETR and supplied the Roboflow Universe
  project `basketball-player-detection-3-ycjdo`.
- **Decision:** Use versioned Universe model
  `basketball-player-detection-3-ycjdo/18` as the single detector for ball,
  players, rim, referees, and its other declared classes. Its domain label is
  `ball`, which satisfies the intended `sports ball` role. Do not add or
  download YOLO. Keep official Apache-2.0 `RFDETRSmall` documented only as an
  inactive contingency if C1 cannot be acquired or benchmarked; it is not part
  of the planned download. Acquire C1 only through pinned `inference-models`
  after CC BY attribution and Roboflow plan/access terms are approved. Prefer a
  provider-confirmed native Core ML package and require CPU fallback.
- **Consequences:** A single inference pass produces every relevant detection,
  avoiding duplicate compute, cross-model confidence calibration, and YOLO's
  AGPL/Enterprise decision. TASK 009 will benchmark C1's `ball` output rather
  than compare detector families. Provider metadata
  and local SHA-256 values must be captured during TASK 008 because Universe
  does not publish the package digest. A Roboflow API key may be used only from
  the environment for the initial model-package fetch; video and frames remain
  local. `rim` and event-like labels are proposals, never proof of a made shot.
  Manual per-scene hoop ROI remains the fallback. Insufficient ball recall or
  unavailable C1 access triggers a new decision gate—possibly the documented
  RF-DETR Small contingency or a separately licensed YOLO—not an automatic
  second model, download, or fine-tuning step.

## D012 — Official RF-DETR Medium (COCO) as the active detector

- **Status:** Accepted by the user
- **Date:** 2026-10-12
- **Context:** At the TASK 007 gate the user chose "RF-DETR detection, medium
  size" instead of the Universe C1 model and asked to test it on the full
  2:55 source. C1 would have required a Roboflow account, its Public-plan terms
  are non-commercial, and its NAS-selected size (possibly a PML-1.0 XL/2XL) was
  undisclosed.
- **Decision:** Use `RFDETRMedium` from `rfdetr==1.11.2` with the official
  COCO checkpoint
  `https://storage.googleapis.com/rfdetr/medium_coco/checkpoint_best_regular.pth`
  (publisher MD5 `7223f764a87b863f02eb8d52bf0ce2ee`, 404,992,918 bytes,
  SHA-256 `749ff6071828aaffac63e204c4f4135ed3d6cdae4d702e086c360edc3b5768c8`).
  Code and weights are Apache-2.0 per the pinned README license table. Keep
  only the `sports ball` and `person` classes. C1 and YOLO are not acquired.
- **Consequences:** No account, API key, or platform terms are needed and the
  license is compatible with future commercial use (COCO image-rights caveat
  remains). COCO has no `rim` class, so the manual per-scene hoop ROI (TASK
  010–011) is the only hoop source. The COCO `sports ball` class is generic;
  domain recall on this small, often-occluded ball is unmeasured until TASK
  009. Fine-tuning remains out of scope without explicit approval.

## D013 — Project-owned weight cache; rfdetr never downloads by itself

- **Status:** Accepted through TASK 008 authorization
- **Date:** 2026-10-12
- **Context:** `RFDETRMedium()` silently downloads `rf-detr-medium.pth` into
  `~/.roboflow/models` when the file is missing, which would bypass the
  approval and checksum rules. The uv-managed Python build also does not read
  the macOS keychain, so plain `urllib` HTTPS failed certificate verification.
- **Decision:** `basketvision models fetch --accept-license` is the only
  download path: HTTPS only, explicit consent, size + publisher MD5 + pinned
  SHA-256, atomic publish under `models/cache/<key>/<revision>/`, and a
  `provenance.json`. The cached filename (`rfdetr-medium-coco.pth`) is
  deliberately not an rfdetr-registered asset name, so rfdetr finds an existing
  file and never fetches anything; the adapter refuses registered names. Every
  load re-hashes the file against the SHA-256 pinned in `configs/models.yaml`.
  TLS is verified against the `certifi` CA bundle (never disabled). Runtime
  dependencies added: `pyyaml`, `certifi`, `rfdetr==1.11.2` (brings PyTorch
  2.14.1, torchvision, transformers, supervision). ML imports stay lazy, so the
  CLI and tests without a model never load torch.
- **Consequences:** Inference is reproducible and fully offline after one
  fetch; construction and inference were verified with sockets blocked. The
  local `.venv` grew from 332 MB to 1.2 GB. MPS is used when available;
  the adapter warms up on MPS and rebuilds on CPU if an operation fails,
  recording the actual device in every run.

## D014 — Label-free ball benchmark until ball boxes exist

- **Status:** Accepted by the user (TASK 009 approved "without annotating")
- **Date:** 2026-10-12
- **Context:** The spec forbids invented detection metrics when no ball boxes
  are labelled; the user wanted results before any manual annotation.
- **Decision:** Report only label-free proxies (confidence bands, multi-ball
  k−1 lower bound, static-object clusters, shot-window coverage around the
  annotated events, emulated sampling rates), cost, and visual evidence
  (overlay videos, zoomed crop sheets). Every output carries an explicit
  disclaimer. The recommendation from these proxies is proposed, not applied
  to `configs/models.yaml`, until the user approves it.
- **Consequences:** Results are available immediately and support choosing the
  crop, input size, confidence bands, and sampling rate, but cannot quantify
  precision or recall; a small labelled sample remains necessary before any
  performance claim.

## D015 — Approved ball-detection operating point after TASK 009

- **Status:** Accepted by the user
- **Date:** 2026-10-12
- **Context:** The label-free TASK 009 benchmark (D014) compared full frame,
  game-area crop, and crop at 704×1248 input, plus confidence bands and
  sampling rates; the user confirmed its recommendation.
- **Decision:**
  - Run the ball detector on the game-area crop only
    (`content_roi` x 115–2089, y 109–1220 for this source), never on the
    screen-recording borders.
  - Model input 704×1248 (`input_shape` in `configs/models.yaml`).
  - Detection floor 0.3; boxes ≥0.5 are confident evidence, 0.3–0.5 are
    candidates that need temporal confirmation
    (`confident_detection_confidence`).
  - Coarse inference at 15 fps (consistent with D007), refining only where
    later tasks need it.
- **Consequences:** ≈95 ms per frame on MPS (≈4 min for the 175 s source at
  15 fps). More ball presence and shorter gaps around shots, but more static
  (bench object, floor marks) and multi-ball false positives, which TASK 012
  tracking must suppress. The crop and the 15 fps rate are applied by
  `models predict --roi` today and must be read from the inference
  configuration when TASK 012 introduces it. `configs/benchmark.yaml` pins its
  own floor (0.15) and explicit 576×576 variants so that TASK 009 remains
  reproducible. These are visual-spot-check choices, not tuned or calibrated
  thresholds; they must be re-checked once ball boxes are labelled.

## D016 — Hoop ROIs as interval annotations in a separate Streamlit app

- **Status:** Accepted through TASK 010 authorization
- **Date:** 2026-10-12
- **Context:** The COCO detector has no rim class (D012); the spec requires a
  manually initialized per-scene hoop ROI with validity intervals, left/right
  handling, and an explicit not-visible state.
- **Decision:** Store ROIs as source-time interval annotations in
  `data/annotations/hoop_rois.json` (Pydantic, atomic writes, identity checks)
  next to the ground truth, rather than in versioned `configs/`, because they
  are human annotations of one specific video. Time outside every interval is
  unknown, never presumed. Edit them in a separate app
  (`apps/hoop_roi_app.py`) to keep the TASK 004–006 app manageable, with
  numeric box entry, a coordinate grid, and prefill from the previous keyframe
  instead of a third-party drawing component.
- **Consequences:** No new dependency; annotations stay out of Git; boxes are
  constant inside an interval until TASK 011 propagation. A visual check video
  (`hoop render`) is the acceptance evidence.

## D017 — Hoop propagation by keyframe-anchored NCC template matching (OpenCV)

- **Status:** Accepted through TASK 011 authorization
- **Date:** 2026-10-13
- **Context:** The TASK 010 boxes are constant inside each interval and absent
  during camera pans (8.41 s of 60 s unknown on `segment_01`). The spec asks to
  propagate between keyframes and to return `unknown`, never a presumed box,
  when reliability is lost. The user had no preference between OpenCV and NumPy.
- **Decision:** Anchor on every visible keyframe and follow it forwards and
  backwards with normalized cross-correlation (`cv2.matchTemplate`,
  `TM_CCOEFF_NORMED`) on a half-resolution grayscale picture, in a window
  around a constant-velocity prediction. A frame gets a box only if the
  slowly updated running template scores ≥ `min_score`, the original keyframe
  template still scores ≥ `min_anchor_score` at that spot (drift guard) and the
  step is plausible; otherwise it is `unknown` with a reason. Passes stop at
  the next keyframe and at manual `not_visible` intervals; disagreeing
  forward/backward boxes give `conflict`. After `max_failed_frames` failures a
  pass is lost and may be reacquired by a whole-picture search above
  `reacquire_min_score`. Box size stays the keyframe size. Thresholds live in
  `configs/hoop_tracking.yaml`. Output is a per-frame `hoop_track.json` under
  `artifacts/runs/` (not written back into the human annotations).
- **Alternatives:** optical flow (sparse features are scarce on the plain wall
  around the rim and are pulled by players), generic trackers (CSRT/KCF need
  opencv-contrib and give no interpretable score), pure NumPy FFT NCC (works,
  as in the TASK 010 draft, but slower).
- **Consequences:** New runtime dependency `opencv-python-headless` (Apache-2.0
  code; the wheel bundles FFmpeg with GPL x264/x265 — only matters for
  redistribution, see `docs/DEPENDENCY_LICENSES.md`). Zoom changes appear as
  `unknown`, not as resized boxes. Reacquisition searches the whole picture and
  could in principle latch onto the other, similar-looking hoop; the side is
  inherited from the anchor, and the overlay video is the review evidence.

## D018 — Ball tracking in camera-compensated coordinates with confidence-gated gap bridging

- **Status:** Accepted through TASK 012 (user: "proseguiamo" after TASK 011)
- **Date:** 2026-10-13
- **Context:** The camera pans continuously, the detector misses the ball in
  flight for up to ~1.3 s, and weak detections (0.3–0.5, about half balls per
  D015) include persistent static false positives (bench object, floor marks).
- **Decision:** Split detection (`ball detect`, model + phase-correlation
  camera motion in one decode, cached as `segment_detections.json`) from
  tracking (`ball track`, pure and fast). Track in camera-compensated
  coordinates; greedy association with a growing gate and gate-relative cost;
  reject > 3000 px/s jumps; bridge gaps longer than one frame and 0.1 s only
  between two confident (≥ 0.5) observations; interpolate (flagged) only gaps
  ≤ 0.35 s and never extrapolate; classify tracks as noise / static (p90
  compensated speed ≤ 200 px/s) / ball; report competing ball tracks instead
  of hiding them. Thresholds in `configs/ball_tracking.yaml`.
- **Alternatives:** Kalman/Hungarian (SORT-style) tracker — more parameters
  for one ball and no clear benefit at this scale; parabolic gap filling —
  would invent trajectories through long detector misses.
- **Consequences:** No new dependency (OpenCV from D017). Missing time stays
  missing (48% on `segment_01`); a ball held still is classified static.
  TASK 013 must work from observed/interpolated points and treat missing
  stretches as unknown.

## D019 — Shot candidates from rim-normalized ball geometry, without filtering

- **Status:** Accepted through TASK 013 authorization
- **Date:** 2026-10-13
- **Context:** TASK 013 must be recall-oriented and must not classify
  made/missed. The camera zooms and pans; the ball is missing about half of
  the time; only two shots are annotated.
- **Decision:** Measure the ball relative to the rim point in rim widths;
  trigger on proximity, approach from above, or the ball disappearing /
  reappearing next to the rim; group triggers < 1 s apart, pad, and split
  overlapping padding halfway so windows never overlap; keep every window
  with its evidence and an `uncertain` flag instead of filtering. Evaluate
  only as coverage of the annotated shots plus visual review of the extras.
  Thresholds in `configs/shot_candidates.yaml`.
- **Consequences:** Extra candidates (inbounds, stoppages, play in the paint)
  are expected and passed on with evidence (e.g. ball never above the rim) for
  TASK 014 to reject with explicit rules.

## D020 — Made/missed rules on observed rim crossings, bounces and exits

- **Status:** Accepted through TASK 014 authorization
- **Date:** 2026-10-13
- **Context:** The spec asks for explicit geometric/temporal rules with reason
  codes and a declared heuristic score, no speculative heuristics and no
  training. Only two real shots are available.
- **Decision:** Classify each TASK 013 candidate from observed (never
  interpolated) ball positions in rim widths: `not_a_shot` if never above the
  rim; otherwise decide on the last downward crossing of the rim height
  (through the rim plus an exit over the net → made; outside → missed), or on
  a bounce at rim height followed by the ball leaving (missed); everything
  else `uncertain`. Score = mean(coverage, margin, agreement), documented as
  not a probability. Thresholds in `configs/shot_rules.yaml`.
- **Consequences:** Decisions are explainable frame by frame in the debug
  clips. Thresholds are fitted to one segment and must be re-checked on more
  annotated footage; missing evidence yields `uncertain`, never a guess.

## D021 — `events.json` with declared anchors and a validating schema

- **Status:** Accepted through TASK 015 authorization
- **Date:** 2026-10-13
- **Context:** The spec requires release and rim-crossing times only when
  observed, a motivated and declared anchor otherwise, null team/points,
  uncalibrated scores, verifiable evidence, provenance and no duplicates.
- **Decision:** A Pydantic `EventsManifest` enforces these invariants and is
  validated before writing. The anchor is the observed crossing through the
  rim, else the closest observed approach, else the candidate's closest
  approach, with `anchor_type` naming the source; `shot_release_sec` stays
  null until a stage observes releases. Fusion verifies the whole input chain
  by SHA-256, discards `not_a_shot` and out-of-segment drafts into a separate
  file, merges same-hoop drafts within 2 s (conflicts → `uncertain`), orders
  by anchor and clips [anchor − 8 s, anchor + 4 s] to the video.
- **Consequences:** Downstream tasks (metrics, clips, montage) read one
  validated file; nothing in it is a guessed timestamp.

## D022 — Optimal 1:1 event matching on anchors, complete segments only

- **Status:** Accepted through TASK 016 authorization
- **Date:** 2026-10-13
- **Context:** The spec asks for 1:1 matching of made events with a
  configurable tolerance (default 3 s), no double matches, documented edge
  cases, and null for zero denominators.
- **Decision:** Compare `anchor_sec` on both sides; assign pairs within
  tolerance with the Hungarian algorithm (SciPy), maximizing matches first and
  then minimizing total absolute error; evaluate only segments whose review is
  completed; treat predicted made shots on annotated uncertain/not-evaluable
  events as ignored; report undefined ratios as null with an explanation.
- **Consequences:** New direct dependency SciPy (BSD-3-Clause, already
  installed via rfdetr). Results are a baseline without pass/fail thresholds.

## D023 — Re-encoded individual clips with probe checks and a time map

- **Status:** Accepted through TASK 017 authorization
- **Date:** 2026-10-13
- **Context:** Clips must start exactly at [anchor − 8 s], be H.264/AAC at the
  original resolution without effects, keep audio in sync when present, and be
  reproducible; the source is VFR.
- **Decision:** Accurate seek and re-encode (libx264 CRF 18, AAC 192k only if
  the source has audio, `-fps_mode passthrough`) one file per exported event,
  named from its ID; probe every clip and abort on any failed check; record
  the first source frame of each clip so clip time maps exactly to source
  time. Overlaps are listed, not merged.
- **Alternatives:** stream copy (fast, lossless, but cuts only at keyframes —
  the clip would start up to a GOP early).
- **Consequences:** Clips are frame-accurate and verifiable; encoding costs a
  few seconds per clip.

## D024 — Event clip window 5 s before / 2 s after the anchor

- **Status:** Accepted — chosen by the user on 2026-10-13 after reviewing the
  first TASK 017 clips
- **Context:** The spec default is [event_time − 8 s, event_time + 4 s]; the
  user found the 12 s clips too long.
- **Decision:** `configs/event_fusion.yaml` sets `clip_pre_sec: 5.0` and
  `clip_post_sec: 2.0`; `events.json` carries the window and the clip export
  uses it unchanged. Unit tests use explicit values, a separate test pins the
  repository config.
- **Consequences:** 7 s clips; on `segment_01` the annotated releases (18 s,
  42 s) stay inside the windows (14.52–21.52 s, 39.15–46.15 s). Longer shot
  build-ups may be cut; the window can be changed in one place.

## D025 — Montage in one encode from per-piece seeked inputs

- **Status:** Accepted through TASK 018 authorization
- **Date:** 2026-10-13
- **Context:** The montage must merge overlapping made windows, keep A/V in
  sync, preserve the original resolution and map output to source time.
- **Decision:** Merge windows first; build the MP4 with one FFmpeg run whose
  inputs are the source seeked accurately per piece, joined by the `concat`
  filter and encoded once with the clip settings. Compute the time map from
  packet presentation times (`read_presentation_times`), check the encoded
  duration against it; write an explicit empty manifest when there is no made
  event.
- **Alternatives:** `trim` filters on one input (decodes the whole source:
  63 s vs 3.9 s here); concatenating separately encoded clips (concat demuxer
  joins are a common A/V drift source).
- **Consequences:** Montage time is exact relative to source frames; cost grows
  with the total highlight length, not the game length.

## D026 — Reviews in a separate file bound to the predictions by SHA-256

- **Status:** Accepted through TASK 019 authorization
- **Date:** 2026-10-13
- **Context:** The spec requires corrections without silently mutating the
  original predictions, and errors that can be investigated visually.
- **Decision:** `reviewed_events.json` stores per-event corrections and added
  missing shots, bound to one `events.json` by SHA-256; if the predictions
  change, old reviews are refused, never re-applied silently. The debug video
  is rebuilt from the verified input chain recorded in `events.json` and shows
  each stage's decision on every frame. The review app is read-only towards
  predictions.
- **Consequences:** A new pipeline run invalidates earlier reviews by design;
  carrying reviews across runs would need an explicit migration step.

## D027 — TASK 020 gate: basketball detector comparison first; teams and players later

- **Status:** Accepted by the user on 2026-10-13
- **Context:** The TASK 020 report recommended B (more labelling). The user
  pointed to Roboflow's basketball articles (player identification; shot
  evaluator) and, after the summary, approved downloading the 10-class
  basketball RF-DETR (Universe `basketball-player-detection-3-ycjdo/18`, C1 of
  TASK 007) and comparing it with the current pipeline, then labelling (B)
  and rule tuning (A). The user also stated that **teams and players** are
  wanted later.
- **Decision:**
  - Next task (020A): acquire C1 under CC BY 4.0 attribution and Roboflow
    Public Plan terms (internal, non-commercial use), API key from the
    environment only; compare on the whole 2:55 video: `rim` vs the approved
    hoop track (measurable), ball in-flight coverage on the annotated shots
    (label-free proxies), `player-jump-shot` vs the annotated releases.
  - ~~`inference-models` 0.39.3 conflicts with the project environment and
    is run in an isolated environment~~ — **corrected by D028**: the conflict
    was a misreading (`rfdetr` accepts `transformers>=5.1,<6`); the user asked
    to fix the project environment instead.
  - Team and player identification (team classification, jersey numbers),
    excluded by spec §0, is a future scope extension requested by the user; it
    is not started now, and `team_id` / `player_id` / `points` stay null until
    a dedicated task defines how they are produced and evaluated.
- **Consequences:** The spec's exclusion of individual player recognition is
  lifted for a later phase by the user's decision; any jersey-number or team
  output will need its own annotations and evaluation.

## D028 — `inference-models` in the project environment

- **Status:** Accepted — requested by the user on 2026-10-13 ("sistema l'env")
- **Context:** D027 claimed `inference-models` 0.39.3 (`transformers<5.16`)
  conflicted with `rfdetr` 1.11.2. Wrong: `rfdetr` requires
  `transformers>=5.1,<6`; 5.19 was only the resolved version.
- **Decision:** Add `inference-models==0.39.3` as a project dependency;
  `transformers` resolves to 5.15.1. `inference-models` needs `opencv-python`
  and its `easyocr` dependency needs `opencv-python-headless`; both install the
  same `cv2` package, so the direct dependency becomes `opencv-python>=4.10,<5`
  and `[tool.uv] constraint-dependencies` pins both at 4.14.0.94 (the version
  all TASK 011–019 results were produced with; OpenCV 5.0 was avoided).
- **Verification:** RF-DETR Medium on 5 frames of `segment_01` gives detections
  identical to the TASK 012 run (same boxes, confidence difference 0.0) after
  the `transformers` downgrade; 233 tests pass.
- **Consequences:** 66 new transitive packages (SAM2, GroundingDINO, EasyOCR,
  doctr, diffusers, …), mostly permissive; three LGPL and four without a
  declared license (see `docs/DEPENDENCY_LICENSES.md`). Heavier install.

## D029 — Basketball RF-DETR: version 13 (downloadable), not 18

- **Status:** Accepted pending user confirmation (2026-10-13)
- **Context:** The user asked to use
  `universe.roboflow.com/roboflow-jvuqo/basketball-player-detection-3-ycjdo`.
  Version 18 (NAS) has no downloadable weights for this account; only the
  cloud endpoint serves it.
- **Decision:** Use version 13 of the same project (RF-DETR Medium, same
  classes and dataset, recall 88.0 vs 78.8, mAP50 84.3 vs 88.2), downloaded
  and verified locally (`docs/MODEL_LICENSES.md`), loaded offline from its
  package directory. YOLO versions are excluded (D011).
- **Quick check (not an evaluation):** on `segment_01` frames where the COCO
  detector loses the ball, v13 finds a ball (≥0.15) in 11/39 frames of the
  missed shot's flight vs 2 for the current model (≥0.3), 36/53 before the made
  shot vs 4, and the rim in 39/39, 37/53 and 18/30 frames of those windows;
  ≈ 60–90 ms/frame on MPS. Low-confidence boxes also appear on players.
- **Alternative:** v18 through Roboflow's cloud endpoint — frames would leave
  the machine; requires the user's explicit consent.

## D030 — Basketball detector for the ball; rim only as proposals

- **Status:** Accepted by the user on 2026-10-13 ("Approvo")
- **Context:** Task 020A: on segment_01 the basketball RF-DETR v13 gives the
  same event decisions as the COCO model with fewer false candidates (3 vs 5),
  fewer static false positives (14 vs 35 tracks), shorter gaps on the made
  shot, 56 vs 102 ms/frame; its rim (median confidence 0.23) and
  jump-shot/ball-in-basket classes are not reliable.
- **Decision:**
  1. `configs/ball_tracking.yaml` now uses `basketball_rfdetr_v13`
     (`ball_class: ball`); the COCO setup is kept as
     `configs/ball_tracking_coco.yaml` for comparisons.
  2. Its rim detections are used only as proposals for the hoop keyframe
     draft, checked by propagation and corrected by the user.
  3. Step B of TASK 020: widen the pilot segment to the whole video, the user
     annotates the remaining shots, then TASK 021 runs the whole video with
     both detectors.
- **Consequences:** Release time stays null; manual hoop keyframes stay the
  hoop reference.


## D031 — Whole video as one segment, per-stage resume

- **Status:** Recorded by Claude on 2026-10-13 (TASK 021); open to the user's review
- **Context:** TASK 021 asks for chunked processing with overlap, cross-chunk
  de-duplication and checkpoint/resume. The source is 2:55 and fits the single
  pilot segment (D030).
- **Decision:** Run the whole video as `segment_01` without chunks. Resume is
  per stage: each stage writes a new output directory, refuses to overwrite
  and verifies its inputs by SHA-256, so a failed run restarts from the last
  completed stage.
- **Consequences:** No resume inside a stage. Longer games will need
  chunking; event fusion already merges duplicates across segments (TASK 015).

## D032 — One-command run and reproducible model acquisition

- **Status:** Recorded by Claude on 2026-10-13 (TASK 022); open to the user's review
- **Context:** TASK 022 requires a documented end-to-end command and a flow
  the user can repeat from a clean checkout. The basketball package was
  acquired by hand in TASK 020A.
- **Decision:**
  1. `basketvision run` chains every stage into numbered directories of one
     run directory, with per-stage resume (D031) and a `pipeline.json`
     summary. Stage configurations come from `--config-dir` (default
     `configs/`), the detector from `--ball-config`.
  2. `models fetch` handles `roboflow_inference` entries: it downloads the
     pinned package (`provider_model_id`, `provider_package_id` in
     `configs/models.yaml`) with `inference-models`, reading the API key only
     from `ROBOFLOW_API_KEY`, verifies size/MD5/SHA-256 and records provenance
     without the key.
- **Consequences:** Reproducing the pilot needs the video, the three
  annotation files, a Roboflow API key and network access once; afterwards
  everything runs offline.

## D033 — Scope extended to the shooter's team and number; contracts first

- **Status:** Accepted — the user started the extension on 2026-10-13
  ("Esegui solo TASK 023") and chose the three options below at the start of
  the task
- **Context:** D027 recorded the user's wish for teams and players;
  `docs/history/SPEC_EXTENSION_TEAMS_PLAYERS.md` (TASK 023–031) plans it. Spec §0
  excludes individual player recognition, and `events.json` 1.0 forces
  `team_id` / `player_id` to `null`.
- **Decision:**
  1. The scope formally includes, for this extension only, the team and
     jersey number of the shooter of each detected shot, a player name only
     from the user's roster, and the count of made shots per team. Points,
     score, scoreboard OCR, advanced statistics and face or biometric
     recognition stay excluded. Every value is `null` unless observed with
     evidence.
  2. `roster.json` 1.0 (two teams, jersey-colour description, optional
     `{number, name}` players; numbers are text so `0` ≠ `00`) is the only
     source of team IDs, numbers and names; it is a gitignored annotation
     bound to the source video, edited in the annotation app.
  3. `ground_truth.json` **1.1** (not the "1.2" written in the extension
     spec, which skipped a version: the file was at 1.0; corrected in the
     spec at the user's choice) adds `shooter_reviewed`, `shooter_team_id`,
     `shooter_jersey_number`. `shooter_reviewed` separates "not annotated
     yet" from "annotated, not observable", which a single `null` could not.
  4. `events.json` **1.1** adds a nullable `shooter` (track, team, number,
     roster name, method, declared heuristic scores, evidence frames,
     provenance); top-level `team_id` / `player_id` (`<team_id>#<number>`)
     must mirror it.
  5. Compatibility: 1.0 files of both kinds load unchanged and are written
     back byte-identical (no new keys), so existing SHA-256 bindings stay
     valid. The fusion stage keeps writing `events.json` 1.0 until TASK 030
     produces shooters.
  6. `player_tracks.json`, the crop-label file and shooter corrections in
     `reviewed_events.json` are recorded as draft contracts in
     `docs/DATA_CONTRACTS.md` and implemented in the task that first writes
     them (TASK 026, 025, 030).
- **Consequences:** No new dependency, model or data. New ground-truth files
  are 1.1; the existing 1.0 ground truth stays 1.0 until shooters are
  annotated (TASK 025, via `GroundTruthManifest.upgraded()`).

## D034 — Label-free player probe at the model's native input size

- **Status:** Recorded by Claude on 2026-10-13 (TASK 024); open to the user's
  review
- **Context:** TASK 024 asks to run v13 with `player*`, `referee` and
  `number` on 1 fps of the video and on every frame of the 9 shot windows,
  with a new configuration, and to judge whether jersey numbers are legible.
  The spec does not define the shot window.
- **Decision:**
  1. A separate command `players probe` with `configs/player_probe.yaml`; the
     registry gained a per-build `classes` override (like `input_shape`), so
     `configs/models.yaml` and the ball pipeline are unchanged.
  2. Model input stays the package's native 640×640. The v13 backbone rejects
     non-square inputs (704×1248 raised a shape error); on 6 spot-check frames
     960² and 1280² cost 2–3.5× (≈ 115 / 215 ms vs 60 ms) without more number
     boxes.
  3. Shot window = [release − 2 s, anchor + 1 s] (anchor when the release is
     null): the shooter before and during the release up to just after the
     rim.
  4. Floor 0.15, counts at ≥ 0.3 (D015), number ownership by
     intersection-over-smaller ≥ 0.9 (extension spec, TASK 028).
- **Consequences:** No new model, library or download. Results are
  label-free counts, sizes and contact sheets for the user's gate decision.

## D035 — TASK 024 gate: team + jersey number; Claude drafts, the user reviews

- **Status:** Accepted by the user on 2026-10-13 ("Approvo TASK 024, scelgo
  (b)"; then "Bozza mia + tua revisione")
- **Context:** TASK 024 found two clearly distinct jerseys and number boxes
  mostly 21–51 px high, legible by eye from ≈ 25 px. TASK 025 asks for the
  shooter's team and number on the 9 shots and ≈ 300 labelled player crops.
  The user asked why the annotation has to be theirs.
- **Decision:**
  1. Scope: team (core output) + jersey number (best effort, `null` unless
     confirmed). TASK 028 stays in the plan.
  2. Ground truth stays a human assertion (D010), independent of the methods
     it will measure. Claude prepares **drafts** by looking at the frames
     (not with the colour/embedding methods of TASK 027): shooter team/number
     per shot and a label per crop. Drafts live in separate fields/files
     marked with their author; a value becomes ground truth only when the
     user saves it in the app and marks the review complete.
  3. The user has no roster: at the user's instruction ("La squadra possiamo
     fare squadra A e squadra B a tua scelta") Claude wrote it with
     `team_a` "Squadra A" (white jersey, red numbers) and `team_b` "Squadra
     B" (dark blue jersey, yellow numbers), no players or names. Player names
     stay `null`; numbers come only from the video.
- **Consequences:** Faster annotation, at the risk of anchoring the reviewer
  on the draft; the files record which values were drafted and who reviewed
  them, so this stays auditable.

## D036 — Player tracking with supervision ByteTrack, camera-compensated

- **Status:** Tracker chosen by the user on 2026-10-14 ("supervision.ByteTrack");
  the remaining choices recorded by Claude in TASK 026, open to review
- **Context:** TASK 026 asks for a player tracker with recorded licenses,
  baseline ByteTrack from `supervision` with the existing camera
  compensation. In the installed `supervision` 0.30.9 (MIT, already a
  dependency of rfdetr) `ByteTrack` is deprecated since 0.28 and removed in
  0.31; its successor is the separate `trackers` package (not installed).
  Options offered: an own ByteTrack-style tracker, `supervision.ByteTrack`,
  or `trackers` (new download).
- **Decision:**
  1. `supervision>=0.30.9,<0.31` becomes a direct dependency (no download;
     the lock only records the direct requirement).
  2. Track each shot window separately on the TASK 024 probe detections
     (every native frame), boxes shifted by the cumulative camera offset
     (phase correlation, as for the ball, D018) before tracking; stored boxes
     stay in source pixels. ByteTrack returns the matched detection boxes, so
     no predicted box is stored.
  3. Class-agnostic duplicate suppression at IoU ≥ 0.7 before tracking: the
     first run gave two tracks per referee in 4 windows (75–123 frames each)
     because the detector puts both `referee` and `player` boxes on one
     referee; suppressed classes stay as votes.
  4. First, untuned parameters: activation 0.5 (D015), lost buffer 30,
     matching 0.8 (IoU ≥ 0.2), frame rate 33.7, 3 consecutive frames.
  5. Label-free checks: track counts and lengths, starts/ends inside the
     window, duplicate frames, and a camera-compensated centre jump > 0.5 box
     heights as a possible identity switch; the overlay video is the
     evidence for the user's visual check (DoD).
- **Consequences:** Upgrading `supervision` to 0.31 will need a migration
  (own tracker or `trackers`). SAM2 was not proposed (slow, MPS support
  unverified). Tracks exist only inside the shot windows.

## D037 — Appearance-aware tracker on trial after ByteTrack identity switches

- **Status:** Trial, recorded by Claude on 2026-10-14; the method is not yet
  accepted
- **Context:** Watching the TASK 026 overlay, the user found identity
  switches in shots 2, 5, 6, 8 and 9 and advised trying other trackers;
  the user then chose an own tracker with appearance (no new library) among
  the options (own appearance tracker, SAM2, `trackers` package).
- **Decision:** `configs/player_tracking.yaml` gains `method: appearance |
  bytetrack` (ByteTrack kept for comparison). The appearance tracker
  (`players/appearance_tracker.py`) uses a torso HSV histogram (Bhattacharyya
  distance; label-free gate 0.5 from the ByteTrack tracks: same track p95
  0.38, different people p5 0.42), two-stage association, re-identification
  of lost tracks, no appearance update from overlapping boxes. A new check
  uses the TASK 025 crop labels: a track holding crops of both teams
  certainly switched.
- **Result so far (both on the same detections):** ByteTrack 137 tracks,
  4 tracks with both teams; appearance tracker 199 tracks (more
  fragmentation), 3 tracks with both teams. The remaining conflicts come
  from detector boxes covering two overlapping players; in shots 5 and 9 the
  shooter gets a new ID at the jump (fragmentation) with the appearance
  tracker, and is merged or re-numbered with ByteTrack.
- **Consequences:** Neither tracker yet meets the DoD; next step is the
  user's choice (see TASK 026 record).

## D038 — Identity by number and team, tracks as fragments; EasyOCR first

- **Status:** Accepted by the user on 2026-10-14 ("Procedi")
- **Context:** Neither ByteTrack nor the appearance tracker kept the
  shooter's identity in the 9 windows (D036, D037): under the basket the
  detector merges or loses overlapping players, and a box-only tracker
  cannot recover who is inside. Teammates wear the same jersey, so colour
  separates teams only. The user proposed recognizing players instead:
  build the list of players from the first 30 s, give each the identity of
  its jersey number, and test recognition and tracking on the remaining
  2:25; and asked to use both the track ID and the identity, for
  robustness. The user left the reader choice to Claude (EasyOCR or a small
  VLM).
- **Decision:**
  1. Identity = team (jersey colour) + jersey number. The tracker gives
     short, conservative fragments (cut rather than swap); every
     observation keeps both its `track_id` and its identity (or unknown).
     A confirmed number propagates along its fragment; two different
     confirmed numbers (or teams) inside one fragment cut it at the switch;
     fragments with the same confirmed identity that do not overlap in time
     are stitched. No guessing: unresolved fragments stay "team X, number
     unknown".
  2. Player list from 0-30 s (Claude proposes, the user confirms); test on
     30-175 s (8 of the 9 shots; shot 1 at 18 s is in the enrolment part).
     Players not in the list are unknown, or added when their number is read
     consistently.
  3. The main risk is reading the digits, so it is measured first (TASK 028
     brought forward, before 027): EasyOCR `english_g2` recognizer alone on
     the v13 `number` boxes (record in `docs/MODEL_LICENSES.md`), against
     ≈ 200 number crops labelled by the user (Claude drafts by eye, without
     OCR, so the ground truth stays independent of the reader).
  4. Evaluation of identity on the test part needs new labels (≈ 300 player
     crops with team and number, Claude drafts, the user reviews), in a
     later task.
- **Consequences:** TASK 026 is closed as "fragments" (its trackers are
  reused, not accepted as identity keepers); TASKS 026-028 become one flow
  (fragments, team, number, identity); the roadmap revision is in
  `docs/history/SPEC_EXTENSION_TEAMS_PLAYERS.md` §3a. A small VLM is the fallback
  reader, proposed only if EasyOCR is insufficient.

## D039 — Jersey-number reading operating point

- **Status:** Accepted by the user on 2026-10-14 ("Si procediamo"); jersey
  rule amended in TASK 027 (ring around the box, see the TASK 027 record)
- **Context:** The first measurement (EasyOCR, 200 reviewed crops) read the
  white jersey well and the navy one poorly, and a plain majority vote along
  tracks was worse than single readings.
- **Decision:** Recognizer input `gray_or_inverted`; readings only on
  `number` boxes with detector confidence ≥ 0.7 and OCR confidence ≥ 0.5;
  numbers resolved against a closed set per jersey (light/dark by
  brightness ≤ 85), where a one-digit reading is compatible with a
  two-digit number containing it; temporal vote with ≥ 3 supporting
  readings, a unique best and ≤ 40% contradicting readings. The
  "yellowness" image was measured and dropped.
- **Consequences:** With an oracle closed set: single 68 correct / 0 wrong
  of 125 legible crops, vote on window crops 50 / 2 of 62. The real closed
  set comes from the player list of the first 30 s (TASK 027), which must
  keep each number in its team's set (a white "0" in shadow must not put 0
  in the navy set).

## D040 — Number in the tracking loop, read only when clearly visible

- **Status:** Accepted by the user on 2026-10-14 ("si confermo, procedi")
- **Context:** The first identity measurement of TASK 027 (fragments, then a
  vote over each whole fragment) gave numbers right 59 / 64 times when it gave
  one, but many fragments mixed two players: 78 conflict segments, and the
  team of those segments was right only half the time. The user judged this
  worse than before and proposed layers: find the player, then the team when
  possible, then a tracker weighted by the classic cues (motion, appearance)
  *and* the jersey number, read only when well visible and re-checked every
  x frames, so that a different number on a track reveals a switch and the
  track no longer follows the player first seen.
- **Decision:**
  1. A number is *clear* when the `number` box has detector confidence
     ≥ 0.7, OCR confidence ≥ 0.7, height ≥ 24 px, lies inside exactly one
     player box, and resolves to one number of the closed set of its
     jersey's team. On the 200 reviewed number crops (TASK 028) this gives
     61 correct, 0 wrong, 0 false readings (in-sample, an anecdote).
  2. The tracker (D037 cost: motion + colour) refuses a box whose clear
     number differs from the track's identity, prefers one with the same
     identity (cost × 0.5), and re-links a lost identified track to its
     number up to 4 box heights away and for ~3 s. A track whose colour team
     is established (≥ 10 votes, 90%) refuses boxes clearly of the other
     team.
  3. Each track re-checks its number at most every 5 frames (~0.15 s, the
     user's x). 2 agreeing checks confirm an identity; 2 agreeing checks of
     another number are a switch: the old identity ends at its last
     agreeing check, the new one starts at its first check, and the frames
     between have no identity. An identity confirmed by one track is taken
     away from any other track holding it.
  4. Identities are carried along a track before its first check and after
     its last, never across a contradicting check.
- **Consequences:** `players identity-features` (one decode of the video)
  and `players track-identities`; `configs/identity_tracking.yaml`. The
  measurement uses the same 300 identity crops and 9 shots as the fragment
  method, so the two are compared directly. After the first measurement two
  settings were added: new players need 2 tracks confirming them (the D038
  rule of 2 fragments; with 1, misreadings added A #5, B #72), and an
  optional carry limit (`max_carry_frames`, default none as approved).
  Amended on 2026-10-14 after the user asked to compare with Roboflow's
  notebook ("si procedi con il punto 1"): an identity needs **3 identical
  consecutive checks** (Roboflow's `ConsecutiveValueTracker(n_consecutive=3)`),
  a switch 3 as well, and is carried at most 33 frames (~1 s) beyond its
  checks. SAM2 is not adopted for now (the user: no reason seen).

## D043 — One detector pass feeds the ball and the player stages

- **Status:** Implemented in TASK 030 (2026-10-14), after the user approved
  TASK 030 ("Si sono convinto")
- **Context:** The player stages need the v13 `player*`, `referee` and
  `number` boxes on every frame. `02_ball_detect` already runs v13 on every
  frame but kept only 5 classes; a second pass (the probe) would cost about
  6 more minutes and needs a ground truth for its shot windows.
- **Decision:** The v13 entry of `configs/models.yaml` keeps also
  `player-in-possession`, `player-layup-dunk`, `player-shot-block`,
  `referee` and `number`; `players identity-features` reads either a
  whole-video probe or `segment_detections.json`. Ball tracking already
  filters the `ball` class, so its result does not change. Stages are
  renumbered (`04_identity_features` … `13_debug`); the player stages run
  only with `--enrolment` and `--player-list`.
- **Consequences:** `segment_detections.json` is larger; runs written
  before are not resumed (other stage names).

## D042 — Shooter = holder of the ball's final ascent

- **Status:** Implemented in TASK 029 (2026-10-14); waiting for the user's
  review
- **Context:** The spec asks for the player nearest to the ball before it
  rises above the rim, with shot classes as support and `null` when
  ambiguous. The nearest player in the last frame picked defenders' raised
  hands after the release.
- **Decision:** Find the ball's final ascent (apex, walk back while rising);
  count, per player track, the frames where the ball is in its upper body
  (≤ 0.1 box heights of the upper 60%) from 0.2 s before the ascent; the
  top holder wins with ≥ 1.5× the next; else the only close candidate with
  a jump-shot / layup-dunk / in-possession class; else `null`. Team and
  number from the D040 identity of that track. Two D040 fixes: tentative
  tracks do not read numbers; a taken identity holds until it is taken.
- **Consequences:** On the 9 annotated shots (in-sample): team 7 correct /
  0 wrong / 2 null; number 4 / 0 / 5. The two nulls are scrums with one
  player of each team on the ball.

## D041 — Roboflow's fine-tuned jersey VLM measured, EasyOCR kept

- **Status:** Measured on 2026-10-14 after the user approved the download
  ("Va bene procedi"); recommendation for the user's gate
- **Context:** The user still saw reading errors and asked to inspect
  Roboflow's notebook, which reads numbers with `basketball-jersey-numbers-ocr/3`
  (SmolVLM-256M + LoRA, trained on NBA crops).
- **Decision:** A pluggable recognizer (`recognizer.package:
  inference-models`, `configs/number_reading_vlm.yaml`, `VlmNumberReader`,
  confidence = product of the generated tokens' probabilities, run locally
  on MPS, weights verified by SHA-256). On the 200 reviewed number crops,
  same scoring as TASK 028 (closed set = the confirmed list):

  | Operating point | EasyOCR ok / wrong / false | VLM ok / wrong / false |
  |---|---|---|
  | every box | 100 / 11 / 49 | 90 / 14 / 39 |
  | detector ≥ 0.7 | 71 / 1 / 3 | 62 / 8 / 3 |
  | D040 clear (det ≥ 0.7, conf ≥ 0.7, ≥ 24 px) | 61 / 0 / 0 | 57 / 5 / 2 |
  | det ≥ 0.7, conf ≥ 0.9 | 62 / 0 / 1 | 58 / 4 / 1 |

  With BGR input (as the notebook's OpenCV frames), det ≥ 0.7, conf ≥ 0.7:
  63 / 3 / 1 (RGB 60 / 6 / 1). EasyOCR stays the reader; the VLM is kept
  as a configuration, not used.
- **Consequences:** 1.36 s per crop (EasyOCR ~10 ms): reading the 4,940
  number boxes of the video would take ~2 h. The remaining identity errors
  are not reading errors of accepted readings (D040).

## D044 — trackers, reid and rfdetr upgraded; ReID measured, not yet adopted

- **Status:** Upgrade approved by the user on 2026-12-26; adopting ReID in the
  tracker is open to the user's decision
- **Context:** `supervision` 0.31 removed ByteTrack (D036). Roboflow released
  BoT-SORT with ReID (`trackers` 2.7) and an OSNet encoder trained on SportsMOT,
  which includes basketball. TASK 032 compares them with the D040 tracker.
- **Decision:**
  1. `rfdetr` 1.14.1, `supervision` 0.34.2, `trackers` 2.7.1, `reid` 0.1.0.
     ByteTrack now comes from `trackers`. Detections of both detectors are
     unchanged on 40 frames each (1,651 boxes, no difference).
  2. BoT-SORT is not adopted: more numbers right on the crops, but teams and
     shooters get worse.
  3. Proposed: keep the D040 tracker and its colour gate, and use the ReID
     distance instead of the colour distance in the association cost.
- **Consequences:** The pipeline still runs the D040 tracker with colour only.
  Measurements: `docs/history/tasks/032-trackers-reid.md`.

## D045 — ReID in the pipeline, together with the jersey colour

- **Status:** Accepted by the user on 2026-12-26 ("integriamo la pipeline"),
  knowing that no second game is available to confirm it
- **Context:** TASK 032: the colour separates teams better, ReID separates
  teammates better. Together they give more numbers right on the identity crops
  (57 / 4 wrong, was 50 / 5) with the same teams and shooters.
- **Decision:** `configs/identity_tracking.yaml` has a `reid` block, on by
  default. The colour gate of D037 still forbids links between different
  jerseys; among the rest the ReID distance replaces the colour distance in the
  cost. `max_distance` 0.3425 is the published SportsMOT value, kept although
  0.2 scored slightly better here, to avoid tuning on this video.
  `identity-features` writes `embeddings.npy`; the encoder is pinned in the new
  `encoders` section of `configs/models.yaml` and fetched with `models fetch`.
- **Consequences:** Features written before need `identity-features` again.
  Removing the block gives the D040 tracker. The weights have no stated license,
  so commercial use needs a check first. All results stay in-sample.
