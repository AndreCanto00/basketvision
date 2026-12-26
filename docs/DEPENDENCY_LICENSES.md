# Dependency and tool licenses

Recorded from installed package metadata and local executable output on
2026-10-12. This document covers dependencies introduced through task 020A (D028). Model weight
licenses are recorded separately in `docs/MODEL_LICENSES.md`.

| Component | Version | Role | Declared license | Commercial-use note |
|---|---:|---|---|---|
| Pillow | 12.3.0 | Runtime contact-sheet composition | MIT-CMU | Permissive; retain required notices when redistributing |
| Pydantic | 2.14.1 | Runtime schema validation | MIT | Permissive |
| Streamlit | 1.65.0 | Local segment-selection UI | Apache-2.0 | Permissive; retain license/notice requirements when redistributing |
| PyYAML | 6.0.3 | Runtime configuration loading (TASK 008) | MIT | Permissive |
| certifi | 2026.7.22 | CA bundle for verified HTTPS weight downloads | MPL-2.0 | File-level copyleft only if the bundle itself is modified |
| opencv-python (+ opencv-python-headless, same version, D028) | 4.14.0.94 | Hoop template matching, grayscale/resize (TASK 011); required by inference-models / easyocr | Apache-2.0 (OpenCV); MIT (packaging) | OpenCV is permissive. The wheel also bundles FFmpeg and codec libraries, including GPL x264/x265; BasketVision does not use OpenCV video I/O, but redistributing the wheel requires honouring `LICENSE-3RD-PARTY.txt` |
| SciPy | 1.17.1 | Optimal 1:1 event matching (TASK 016; already installed via rfdetr, now declared) | BSD-3-Clause | Permissive |
| rfdetr | 1.14.1 | RF-DETR detector runtime (TASK 008) | Apache-2.0 | Permissive; XL/2XL weights (PML-1.0) are not used |
| PyTorch | 2.14.1 | rfdetr dependency; MPS/CPU inference | Apache-2.0 AND BSD-2/3-Clause AND MIT AND BSL-1.0 (declared) | Permissive set |
| torchvision | 0.29.1 | rfdetr dependency | BSD | Permissive |
| transformers | 5.15.1 (was 5.19.0; D028) | rfdetr dependency (DINOv2 backbone code; no hub download for Medium) | Apache-2.0 | Permissive |
| supervision | 0.34.2 | rfdetr and trackers dependency; direct dependency `>=0.34.2,<0.35` (D044) | MIT (`LICENSE.md`, Copyright (c) 2022 Roboflow) | Permissive |
| trackers | 2.7.1 | player tracking (ByteTrack), D044 | Apache Software License (package metadata) | Permissive |
| reid | 0.1.0 | ReID encoder used in TASK 032, D044 | Apache-2.0 (package metadata) | Permissive |
| gdown | 7.0.1 | `reid` dependency | MIT License (package metadata) | Permissive |
| beautifulsoup4 | 4.15.0 | `gdown` dependency | MIT License (package metadata) | Permissive |
| soupsieve | 4.1.6 | `beautifulsoup4` dependency | MIT (package metadata) | Permissive |
| PySocks | 1.7.1 | `gdown` dependency | BSD (package metadata) | Permissive |
| jsonargparse | 4.55.0 | `trackers` dependency | MIT (package metadata) | Permissive |
| docstring-parser | 0.18.0 | `jsonargparse` dependency | MIT License (package metadata) | Permissive |
| NumPy | 2.4.6 | Frame arrays | BSD-3-Clause and others (declared) | Permissive |
| ruff | 0.14.14 | Development lint | MIT | Development-only |
| pytest | 8.4.2 | Development tests | MIT | Development-only, permissive |
| iniconfig | 2.3.1 | pytest dependency | MIT | Development-only, permissive |
| packaging | 26.3 | pytest dependency | Apache-2.0 OR BSD-2-Clause | Development-only, permissive choice |
| pluggy | 1.6.0 | pytest dependency | MIT | Development-only, permissive |
| Pygments | 2.21.0 | pytest dependency | BSD-2-Clause | Development-only, permissive |
| FFmpeg/ffprobe | 8.1.1 Homebrew build | Separate system executables | GPL-3.0-or-later reported by `ffmpeg -L` | Invocation is out-of-process; redistribution of the executable requires GPL compliance |

Pillow's installed license text is located at
`.venv/lib/python3.11/site-packages/pillow-12.3.0.dist-info/licenses/LICENSE`.
Transitive packages of rfdetr not listed here (for example requests, tqdm,
huggingface-hub) are recorded in `uv.lock`; the ones checked declare
Apache-2.0, MIT, or MPL-2.0.
Selenium was used transiently for the TASK 004 screenshot and was not added to
`pyproject.toml` or `uv.lock`.
OpenCV's bundled third-party notices are in
`.venv/lib/python3.11/site-packages/opencv_python_headless-4.14.0.94.dist-info/LICENSE-3RD-PARTY.txt`
(recorded 2026-10-13; bundled `.dylibs` include libx264 and libx265).

## `inference-models` and its dependencies (D028, 2026-10-13)

`inference-models` 0.39.3 (Roboflow; Apache-2.0 per its repository, no license
field in the wheel metadata) loads Roboflow-hosted models such as the
basketball RF-DETR (C1). It brought 66 transitive packages. Declared licenses
from the installed metadata:

- Permissive (Apache-2.0 / MIT / BSD / ISC): accelerate, diffusers, easyocr,
  python-doctr, rf-groundingdino, rf-sam-2, timm, peft, onnx, sentencepiece,
  segmentation-models-pytorch, scikit-image, shapely, h5py, httpx, hydra-core,
  omegaconf, pyvips, pycocotools, gitpython, pypdfium2 and the remaining small
  utilities (full list in `uv.lock`).
- **LGPL** (used as unmodified Python libraries): cairosvg (LGPL-3.0-or-later),
  num2words (LGPL), python-bidi (LGPL).
- **No license declared in metadata — to verify before any redistribution:**
  inference-models, rf-clip, rf-segment-anything, addict.

None of these packages ship model weights; models fetched through
`inference-models` carry their own licenses (`docs/MODEL_LICENSES.md`).

