# TASK 007 — Model and license inventory

## Scope

TASK 006 was explicitly approved before this work began. TASK 007 performed
source, provenance, license, access, and Apple-runtime research only. It did not
install ML packages, retrieve provider metadata using credentials, download
weights/model packages/datasets, create a model cache, run inference, or inspect
new video frames.

The initial three-model COCO shortlist was revised after the user explicitly
selected RF-DETR and supplied a domain-specific Universe model.

## Deliverables

- `docs/MODEL_LICENSES.md`: official-source inventory, selected RF-DETR model,
  inactive contingency, immutable identities, license/access separation, Apple
  Silicon plan, and approval checklist.
- `DECISIONS.md` D011: revised RF-DETR decision and manual-hoop fallback.
- `docs/history/PROGRESS.md`, `ARCHITECTURE.md`, and `README.md`: current checkpoint and
  boundary documentation.

## Outcome

The selected detector is Roboflow Universe
`basketball-player-detection-3-ycjdo/18`, an RF-DETR NAS model with domain
classes including `ball`, `player`, `rim`, and `referee`. Its `ball` class
satisfies the intended generic `sports ball` role, so the user directed that one
RF-DETR pass handle every detection. YOLO is excluded. Official `RFDETRSmall`
remains documented only as an inactive contingency if C1 cannot be used.

The Universe page reports aggregate mAP@50 88.2%, precision 93.1%, and recall
78.8% over a 654-image project, but publishes neither per-class metrics nor a
validation protocol. These numbers are not BasketVision performance evidence.
Its versioned remote identity is recorded, while artifact hashes remain
unavailable until an approved provider retrieval.

The domain model is intended for one local inference pass through pinned
`inference-models[coreml]==0.39.3`: select Core ML only if provider metadata
confirms that package, otherwise CPU. The initial package fetch requires a
Roboflow API key and must not upload the video. CPU remains the required runtime
fallback.

The manual per-scene hoop ROI remains normative even though the domain model
has a `rim` class. Event-like model labels are candidate evidence only and can
never establish a made basket by themselves.

## Verification performed

- Reviewed the supplied Universe project and official RF-DETR documentation.
- Reviewed official package/release/license metadata for `rfdetr==1.11.2` and
  `inference-models==0.39.3`.
- Recorded PyPI publishing commits and wheel SHA-256 values.
- Reviewed the pinned RF-DETR weight registry and obtained HTTP headers only
  for the Small checkpoint; no artifact body was downloaded.
- Separated project/dataset CC BY 4.0, Apache-2.0 architecture/runtime terms,
  COCO image-rights caveats, and Roboflow service-plan restrictions.
- Verified the target environment is arm64 macOS 26.5.1 / Python 3.11.9 and
  that no Torch, RF-DETR, or Roboflow inference module is installed.
- Re-ran the existing project tests and repeated the no-model/cache audit after
  documentation changes.

## Results — 2026-10-12

- User model-family selection: PASS — RF-DETR is the only active family.
- Immutable package metadata: PASS — pinned versions, commits, wheel hashes,
  model ID, weight URL, publisher MD5, and byte size are recorded where public.
- Official-source link check: PASS with one documented transport exception —
  12/13 URLs returned HTTP 200 to `curl`; Universe rejected the non-browser
  client with HTTP 403, while the same official page was successfully inspected
  through the browser and exposed the recorded model data.
- Universe artifact digest: DEFERRED — the public page exposes no artifact
  digest; TASK 008 must verify provider checksums and compute SHA-256 after an
  approved download.
- Model/cache audit: PASS — no model artifact/cache was added.
- Dependency audit: PASS — no ML dependency was added to `pyproject.toml` or
  `uv.lock`.
- `uv lock --check`: PASS — 48 packages resolved, lockfile current.
- `uv run pytest -q`: PASS — 63 tests in 3.71 seconds.

## Status

BLOCKED at the mandatory C1 license/access gate. TASK 008 has not
started. It may start with C1 only after the user explicitly accepts CC BY 4.0
attribution, authenticated local-package retrieval, and the applicable Roboflow
plan terms. C2 and YOLO are not scheduled and require no approval now.
