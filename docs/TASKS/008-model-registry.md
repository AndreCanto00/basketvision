# TASK 008 — Model registry, adapter and cache

## Authorization and scope

On 2026-10-12, after the post-TASK 007 review, the user approved: the 008-pre
housekeeping step, the 008a/008b split, the official **RF-DETR detection
Medium** model instead of the Universe C1 candidate (D012), and testing it on
the complete 2:55 source for now. Downloading the Apache-2.0 Medium checkpoint
was part of that instruction.

Not in scope: benchmarking against labels (TASK 009), hoop ROI, tracking,
events, fine-tuning.

## 008-pre — housekeeping

- `git init` with a baseline commit of the approved TASK 001–007 state; no
  video, annotation, weight, or artifact is tracked.
- Shared helpers in `basketvision.utils` (`files`, `parsing`, `process`)
  replace copies in `metadata.py`, `sampling.py`, `segments.py`, `storage.py`.
- `BasketVisionError` base; the CLI turns any domain error into
  `error: ...` with exit code 2.
- Runtime `assert`s in segment extraction replaced by explicit errors.
- `ruff` added to the dev group (lint only); all findings fixed. Typographic
  symbols in the Italian UI are allowed explicitly.
- Streamlit `AppTest` timeout raised from 10 s to 30 s: the first run of this
  review failed once on a cold start (16 s suite) and passed on reruns.

## 008a — registry, adapter contract, cache

- `configs/models.yaml` + `basketvision.config` (D013, `docs/DATA_CONTRACTS.md`).
- `models/base.py`: `DetectorAdapter.predict(frame, roi=None) ->
  PredictionResult` with RGB uint8 validation, ROI crop and mapping back to
  full-frame integer `xyxy`, clipping, class/threshold filtering, latency.
- `models/cache.py`: consented HTTPS-only download, size/MD5/SHA-256
  verification, atomic publish, `provenance.json`; loads re-verify SHA-256.
- `models/registry.py`: lazy adapter lookup, `mps → cpu` device resolution,
  `build_detector` refuses unapproved or unverified weights.
- `models/run.py`: `predict_frames` over a TASK 003 frames manifest, writing
  `detections.json` and optional overlays atomically.
- CLI: `models list`, `models fetch [KEY] --accept-license`,
  `models predict --frames-manifest ... --out ... [--model] [--device]
  [--no-overlays]`.

## 008b — RF-DETR Medium adapter

- `models/adapters/rfdetr.py`: only Apache variants (`RFDETRNano|Small|Medium|
  Large`); refuses rfdetr-registered weight filenames so the library cannot
  self-download; warm-up on MPS with CPU rebuild on failure.
- Weights fetched once; MD5 matched the publisher registry, SHA-256 pinned in
  `configs/models.yaml`.

## Defect found and fixed in TASK 003 code

Sampling the full source at 0.5 s (351 frames) failed with FFmpeg
`Cannot allocate memory`: the sampler joined one `eq(n,…)` term per frame into
a flat `+` chain, and FFmpeg's expression parser fails beyond roughly 100–150
terms (measured with a synthetic source: 100 OK, 150 fail). Earlier runs used
only 6 frames. The expression is now a balanced tree (depth `O(log n)`;
2,000 terms verified). A new integration test samples 160 frames and was
confirmed to fail on the previous code and pass on the fix.

The source also has one 0.45 s PTS gap at 1.55 s (all other gaps ≤ 0.067 s),
so `--every-sec 0.25` is correctly refused; 0.5 s was used.

## Commands executed

```bash
git init && git commit                     # baseline
uv lock && uv sync --locked
uv run ruff check src apps tests
uv run pytest -q
uv run basketvision models fetch rfdetr_medium_coco --accept-license
uv run basketvision models list
uv run basketvision video frames data/raw/game.mp4 --every-sec 0.5 \
  --out artifacts/runs/task_008_frames_0p5/
uv run basketvision models predict \
  --frames-manifest artifacts/runs/task_008_frames_0p5/frames_manifest.json \
  --out artifacts/runs/task_008_smoke_mps/
```

Plus two scratch checks (not committed): model construction and inference
with `socket.connect` blocked, and an MPS-vs-CPU comparison on 20 frames.

## Results — 2026-10-12

- `uv lock` / `uv sync --locked`: PASS.
- `ruff check`: PASS.
- `pytest`: PASS — 102 tests in ≈4–5 s (63 before this task; +10 utils/CLI,
  +27 model registry/cache/adapter/run, +2 sampler regression).
- Weights: 404,992,918 bytes, MD5 `7223f764a87b863f02eb8d52bf0ce2ee` (matches
  publisher), SHA-256
  `749ff6071828aaffac63e204c4f4135ed3d6cdae4d702e086c360edc3b5768c8`; download
  12 s.
- Offline: build + inference succeeded with all socket connections blocked.
- MPS vs CPU (20 frames, 468 CPU detections): same detection counts on every
  frame, max box difference 0 px, max confidence difference 0.0006.
- Model build: MPS 6.7 s (incl. warm-up), CPU 0.8 s. Single-frame latency on a
  2204×1484 frame: MPS ≈42 ms, CPU ≈126–146 ms.

### Smoke run on the full 2:55 source (MPS)

`artifacts/runs/task_008_smoke_mps/detections.json`, 351 frames at 0.5 s,
threshold 0.15 (exploratory, not tuned):

- Latency mean 46.2 ms, p50 44.8 ms, p95 52.0 ms, max 144.2 ms; wall 23.9 s;
  14.7 frames/s including JPEG decode and overlay writing.
- Peak RSS 1.13 GB; MPS driver allocation 1.31 GB.
- `person`: 8,131 detections, present in 351/351 frames.
- `sports ball`: 542 detections in 229/351 frames; median confidence 0.24, max
  0.90.

Visual checks of overlays (qualitative only, no ball bounding-box ground
truth exists):

- 19.02 s (`frame_0038`, annotated made shot, rim crossing 19.0 s): ball in
  flight near the top of the frame detected at 0.86 — plausible true positive.
- 78.02 s (`frame_0156`): two stationary false positives (0.42, 0.37) at the
  bottom left. The same pattern (paired boxes around y≈1150–1220) recurs
  across many frames, e.g. 76–80 s and 135–142 s. *Correction (TASK 009):*
  zoomed crops show these are reddish marks on the parquet near the bottom
  edge of the picture, not the railing fixtures as first described.
- 43.52 s (`frame_0087`, near the annotated missed shot): the only
  `sports ball` box (0.30) is on a window frame — false positive.
- The game picture occupies only about 1970×1110 px of the 2204×1484 screen
  recording (black/grey borders), and the model resizes the whole frame to
  576×576, so the ball is only a few model pixels wide.

These observations are not detection metrics; TASK 009 needs manually labelled
ball boxes before any precision/recall is reported.

## Artifacts

- `models/cache/rfdetr_medium_coco/1.11.2/rfdetr-medium-coco.pth` and
  `provenance.json` (gitignored).
- `artifacts/runs/task_008_frames_0p5/` (351 JPEGs, manifest, contact sheet;
  86 MB).
- `artifacts/runs/task_008_smoke_mps/detections.json` and `overlays/`.

## Limits and open issues

- Only one source video (175 s) and two annotated events; no ball boxes.
- Static false positives on floor marks (see the TASK 009 correction above)
  suggest that a crop of the game area and/or a higher confidence floor or
  temporal consistency are needed; to be measured in TASK 009, not tuned here.
- `rfdetr` emits deprecation/user warnings (e.g. `torch.jit.script`,
  unoptimized inference); they are harmless and left visible.
- Inference is not yet `optimize_for_inference`-compiled; latency is the plain
  eager path.

## Status

COMPLETED — awaiting user approval before TASK 009.
