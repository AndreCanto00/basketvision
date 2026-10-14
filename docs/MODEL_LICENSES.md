# Model and weight inventory

Research date: 2026-10-12. This document implements TASK 007. It is an
engineering inventory, not legal advice.

No package, checkpoint, model package, dataset, or model cache was downloaded
while preparing this inventory. The user selected RF-DETR as the model family
and supplied the Roboflow Universe project below. Download remains disabled
until the user explicitly accepts the per-asset terms summarized here.

## Active model — D012 (updated 2026-10-12, TASK 008)

At the TASK 007 gate the user selected the official RF-DETR **Medium**
detection model. It replaces C1 below, which was never acquired.

| Field | Value |
|---|---|
| Package | `rfdetr==1.11.2` (PyPI wheel SHA-256 `2f23589567123b59302f1cfa9d14d23630f9f583ee6f3468c5891e33fb103b2a`) |
| Class / input | `RFDETRMedium`, 576×576, 33.7M parameters |
| Weights URL | `https://storage.googleapis.com/rfdetr/medium_coco/checkpoint_best_regular.pth` |
| Publisher MD5 | `7223f764a87b863f02eb8d52bf0ce2ee` (rfdetr 1.11.2 `model_weights.py`; matched the bucket `x-goog-hash` and the download) |
| SHA-256 (computed) | `749ff6071828aaffac63e204c4f4135ed3d6cdae4d702e086c360edc3b5768c8` |
| Size | 404,992,918 bytes |
| Code license | Apache-2.0 |
| Weights license | Apache-2.0 (README model table at tag 1.11.2: RF-DETR-N/S/M/L Apache 2.0; XL/2XL PML 1.0) |
| Training data | COCO 2017: annotations CC BY 4.0; source images keep their individual Flickr terms |
| Classes used | `sports ball` (COCO id 37), `person` (id 1); no `rim` class |
| Published accuracy | COCO AP50 73.6, AP50:95 54.7 (publisher figures, not BasketVision evidence) |
| Local runtime | PyTorch 2.14.1 on MPS (measured ≈45 ms/frame) with CPU fallback (≈130 ms/frame); no network at load |

Sources: [README and license table at 1.11.2](https://github.com/roboflow/rf-detr/blob/1.11.2/README.md),
[pinned weight registry](https://github.com/roboflow/rf-detr/blob/1.11.2/src/rfdetr/assets/model_weights.py),
[PyPI 1.11.2](https://pypi.org/project/rfdetr/1.11.2/).

Because the adapter accepts only Apache-designated variants
(`RFDETRNano|Small|Medium|Large`), a PML-1.0 XL/2XL model cannot be enabled by
configuration alone. The sections below are the TASK 007 inventory, kept for
the record.

## Basketball model acquired — D029 (2026-10-13, task 020A)

The user asked to use the Universe project
`roboflow-jvuqo/basketball-player-detection-3-ycjdo`. Version 18 (RF-DETR NAS,
mAP50 88.16) is **not downloadable**: both the `inference-models` weights
endpoint and the legacy local-inference endpoints answer "model not found /
no trained model" for it with the user's key — it is served only by
Roboflow's cloud endpoint, which would send frames off the machine. The
downloadable RF-DETR versions of the same project are v13, v8, v6, v5, v2
(v16, v12, v11, v4, v1 are YOLO: excluded, D011). **v13** was acquired:

| Field | Value |
|---|---|
| Model ID | `basketball-player-detection-3-ycjdo/13` (same 654-image dataset as v18, splits 464/96/94) |
| Architecture | RF-DETR Medium (`rfdetr-medium`), training input 640×640 |
| Classes | ball, ball-in-basket, number, player, player-in-possession, player-jump-shot, player-layup-dunk, player-shot-block, referee, rim (+ internal background class removed) |
| Publisher metrics (their test data) | mAP50 84.29, precision 73.23, recall 88.00 |
| Package | `8b8da2fe824240522a39f3cde41aafae` (torch, fp32, `trustedSource`), via `inference-models` 0.39.3 |
| Weights `weights.pth` | 133,809,982 bytes; MD5 `01bcdd06ed2e2e13355bf0cf97b391f6` (provider, verified on download); SHA-256 `b736b3d8e66a8c780ca75bff25f37c80cdcd47db4b6292b4edf72d049fde2668` |
| Other files | `class_names.txt` SHA-256 `574008e0…5700`; `inference_config.json` `f243a94a…7dfb`; `model_type.json` `0f29a652…34c6f` |
| Cache | `models/cache/roboflow/` (gitignored); loads offline from the local package directory |
| License | dataset/model page: **CC BY 4.0** (attribution to the Roboflow Universe project required); RF-DETR code Apache-2.0; Roboflow Public Plan terms: internal, non-commercial use |
| Access | Roboflow API key from the macOS Keychain (`basketvision-roboflow`), passed only as an environment variable to the download process; never written to files or logs |
| Reproducible acquisition (TASK 022) | `ROBOFLOW_API_KEY=… basketvision models fetch basketball_rfdetr_v13 --accept-license` downloads the pinned package with `inference-models` into `models/cache/roboflow/`, copies the five package files to `models/cache/basketball_rfdetr_v13/13/`, verifies size, MD5 and SHA-256, and writes `provenance.json` without the key |

Attribution: "basketball-player-detection-3" by Roboflow (roboflow-jvuqo),
Roboflow Universe, CC BY 4.0.

## Jersey-number recognizer — D038 (2026-10-14, TASK 028)

Approved by the user on 2026-10-14 ("Procedi", after the proposal below).
No download: the files were already on the machine (`~/.EasyOCR/model/`,
dated 2025-10-20, fetched outside this project) and are hard-linked into the
cache. Only the recognizer is used; the CRAFT text detector is not loaded
(the v13 `number` boxes locate the digits).

| Field | Value |
|---|---|
| Package | `easyocr==1.7.2` (already locked as a dependency of `inference-models`) |
| Code license | Apache-2.0 (`easyocr-1.7.2.dist-info/LICENSE`) |
| Model | `english_g2` (generation-2 recognizer, `model_script: english`) |
| Weights URL (publisher) | `https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/english_g2.zip` |
| Publisher MD5 | `5864788e1821be9e454ec108d61b887d` (easyocr 1.7.2 `config.py`; matches the local file) |
| SHA-256 (computed) | `e2272681d9d67a04e2dff396b6e95077bc19001f8f6d3593c307b9852e1c29e8` |
| Size | 15,143,997 bytes |
| Cache | `models/cache/easyocr_english_g2/1.7.2/english_g2.pth` (gitignored); verified by SHA-256 before every load; EasyOCR downloads disabled |
| Weights license | **Not declared separately.** The repository (code and released models) is Apache-2.0; no model card or separate weights license is published. Recorded as "Apache-2.0 repository, weights license not stated" |
| Training data | Not documented by the publisher |
| Runtime | CPU (≈ 10 ms per number box), digits 0-9 only |
| Not used | `craft_mlt_25k.pth` (MD5 `2f8227d2…9ec1` matches the package; NAVER Clova CRAFT detector, release `pre-v1.1.6`) |

Fallback if the measurement is insufficient: a small VLM (e.g. SmolVLM2),
to be proposed with its own record before any download.

## Jersey-number VLM — measured, not adopted (2026-10-14, TASK 027, D041)

Download approved by the user on 2026-10-14 ("Va bene procedi"); v3 fetched
with `inference-models` into `models/cache/roboflow/` (gitignored), package
`140248272b004184149f4941aba02152`: `adapter_model.safetensors` 6,242,288 B,
SHA-256 `f7b243abcdaaeee2a5ae6888cd86872c1046ee4187ccaf7de2c05b5f1c1f32ba`;
`base/model.safetensors` (SmolVLM-256M) 513,028,808 B, SHA-256
`74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e`. The base
model card states **Apache-2.0** (Hugging Face; base models SmolLM2-135M-
Instruct and SigLIP base patch16-512); the adapter card has no license text.
Measured on the 200 reviewed number crops: less accurate than EasyOCR and
~135× slower (1.36 s per crop on MPS); not adopted (D041).

### Proposal record

Proposed after the user asked to inspect Roboflow's basketball notebook
(`roboflow-ai/notebooks`, "basketball-ai-how-to-detect-track-and-identify-
basketball-players"), which reads numbers with this model. **Nothing is
downloaded.** Facts from the Roboflow API project metadata (read with the
user's key on 2026-10-14) unless marked otherwise.

| Field | Value |
|---|---|
| Project | `roboflow-jvuqo/basketball-jersey-numbers-ocr` (Roboflow Universe, public, publisher Roboflow), type `text-image-pairs` |
| Dataset | 3,615 jersey-number crops (2,891 train / 364 valid / 360 test), 224 × 224 stretched; per the blog, 2025 NBA playoff footage, labels drafted by SmolVLM2 and corrected by hand |
| Versions with a model | v3 (2025-06-09, 3,136 images): `smolvlm-256m-peft` "SmolVLM (256M) LoRA", 14 epochs, best val loss 0.082 — **the one used in the notebook**; v4 and v7 (2025-09-29 / 2025-11-05): `smolvlm2-peft` "SmolVLM2 LoRA", val loss 0.056; v6: `florence-2-base-peft`, val loss 0.227 |
| Published accuracy | API: none (mAP/precision/recall "NaN"). Blog: SmolVLM2 zero-shot 56%, fine-tuned 86% (test set of the NBA data); not our footage |
| Dataset / model license | Project page: **CC BY 4.0** (attribution required). Roboflow Public Plan terms apply as for the v13 detector: internal, non-commercial use |
| Base model license | SmolVLM / SmolVLM2 by Hugging Face (HuggingFaceTB): Apache-2.0 per the Hugging Face model cards — **to verify** on the exact base checkpoint, which the metadata does not name (SmolVLM2 size of v4/v7 unknown: 256M, 500M or 2.2B) |
| Weights license | LoRA adapter trained by Roboflow on the CC BY 4.0 data: recorded like the v13 detector (CC BY 4.0 + plan terms); no separate weights license published |
| Size | Unknown until the package metadata is read; 256M parameters ≈ 0.5 GB in bf16 plus the adapter. A 2.2B base (≈ 4.5 GB) would not fit the free disk (≈ 2.7 GB) |
| Local runtime | `inference-models==0.39.3` (locked) has a Hugging Face backend for `smolvlm-v2` (`models/smolvlm/smolvlm_hf.py`); `transformers 5.15.1` and `peft 0.21.2` are already installed. MPS support to verify. Roboflow's serverless endpoint is **not** used (crops would leave the machine) |
| Access | `ROBOFLOW_API_KEY` from the Keychain, passed to the download process only, as for the detector |
| Plan if approved | Fetch v3 (smallest, the notebook's), verify hashes and size, record provenance; measure on the 200 reviewed number crops of TASK 028 exactly like EasyOCR (single readings, closed set, false readings on illegible crops), offline. v7 only if v3 is weak and the disk allows |

## Decision summary (TASK 007, superseded by D012)

The selected detector is C1 RF-DETR NAS. It exposes `ball`, `player`, `rim`,
`referee`, and six other basketball classes, so one inference pass will provide
all detections. The domain label `ball` satisfies the intended COCO `sports
ball` role. YOLO is excluded. C2 is retained only as an inactive RF-DETR
contingency if C1 cannot be acquired or benchmarked. Published metrics are
context only and are not BasketVision results.

| Priority | Candidate | Intended role | Published evidence | Terms | Apple Silicon plan | Gate |
|---|---|---|---|---|---|---|
| 1 | `basketball-player-detection-3-ycjdo/18` (RF-DETR NAS) | Single detector for ball, players, rim, referees, and remaining domain classes | 654-image project; aggregate mAP@50 88.2%, precision 93.1%, recall 78.8% | Project page declares CC BY 4.0; RF-DETR object detection Nano–Large is Apache-2.0; Roboflow service-plan terms still apply | Prefer the downloaded native Core ML package; CPU fallback; verify resolved backend | **Selected technically; explicit terms/access approval required** |
| — | `RFDETRSmall` from `rfdetr==1.11.2` | Inactive contingency only | COCO AP50 72.1, AP50:95 53.0; 32.1M parameters; 512 px | Package and designated Small weights Apache-2.0; COCO image-rights caveat remains | Not scheduled | **Do not download** |

The former DETR, Faster R-CNN, and YOLO11 candidates are not active. Because C1
already detects the ball, adding YOLO would duplicate inference and introduce
an unnecessary AGPL/Enterprise decision.

## C1 — Roboflow Universe basketball RF-DETR NAS

### Asset and immutable identity

- Project: [`basketball-player-detection-3-ycjdo`](https://universe.roboflow.com/roboflow-jvuqo/basketball-player-detection-3-ycjdo)
- Selected versioned model ID: `basketball-player-detection-3-ycjdo/18`
- Publisher shown by Universe: Roboflow
- Model type shown by Universe: `RF-DETR NAS`
- Model date shown by Universe: 2026-04-16
- Dataset version: `basketball-player-detection-3-ycjdo/18`
- Dataset size: 654 images
- Classes: `ball`, `player`, `number`, `referee`, `ball-in-basket`,
  `player-in-possession`, `player-jump-shot`, `player-layup-dunk`,
  `player-shot-block`, and `rim`.

Version `/18` is the reproducible remote identity. Universe does not publish a
direct artifact URL, byte size, or digest on the model page. TASK 008 must use
the provider metadata, record the selected package/backend IDs and provider
checksums, then compute a SHA-256 over every downloaded model file before it can
be loaded again.

### Scope and evidence

Universe reports aggregate mAP@50 88.2%, precision 93.1%, and recall 78.8% for
the displayed version. The page does not publish per-class ball/rim metrics,
the validation split, camera domains, or a textual project description.
Consequently these figures cannot establish recall on the screen recording.

`ball` and `rim` are directly relevant to the next benchmark. Event-like labels
such as `ball-in-basket` and `player-jump-shot` must not be treated as proof of a
made basket: the normative pipeline still requires timestamped visual evidence,
temporal rules, and explicit uncertainty.

### Licensing and access conditions

- The Universe page declares CC BY 4.0 and its citation block identifies that
  declaration as the dataset license. Attribution to the published project is
  therefore mandatory when the dataset/model is used.
- Roboflow's licensing table lists RF-DETR object detection Nano through Large
  as Apache-2.0 and commercially usable without a separate commercial model
  license. The exact NAS-selected size is not disclosed on the Universe page.
- `inference-models` code is Apache-2.0 and supports versioned custom Roboflow
  model IDs and self-hosting.
- The platform terms are separate from the model license. Roboflow's Public
  Plan terms restrict service use to internal, non-commercial use. A future
  commercial or external deployment therefore needs an appropriate Roboflow
  plan/agreement even though RF-DETR itself is permissive.
- No assumption is made that the CC BY label alone is a standalone binary
  checkpoint license. TASK 008 may proceed only after the user accepts CC BY
  attribution and confirms that their Roboflow account/plan covers the intended
  use.

Primary sources:

- [Universe project, version, classes, metrics and declared license](https://universe.roboflow.com/roboflow-jvuqo/basketball-player-detection-3-ycjdo)
- [Roboflow model licensing table](https://roboflow.com/licensing)
- [Roboflow platform terms](https://roboflow.com/terms)
- [Inference Models public API and custom-model loading](https://inference-models.roboflow.com/)

### Local/offline and Mac plan

Use `inference-models[coreml]==0.39.3`, pinned to PyPI publishing commit
`056b7d43bde27f3e17e39835ce930f3c45de57d9`. The published wheel SHA-256 is
`eb9c9b1ab5fca3d4f07b1a73e492d267d1bb7e595ea1102e77ba00f1ec1be85a`.
The package requires Python 3.10–3.13 and the target is arm64 macOS 26.5.1 with
Python 3.11.9.

The initial metadata/package retrieval requires HTTPS and a Roboflow API key.
The key must be read from an environment variable, never written to YAML, JSON,
logs, manifests, or source. Only model metadata and model files may cross the
network; the source video and extracted frames remain local. After the package
is cached and hashed, TASK 009 must load it from the local cache without a
network dependency.

Roboflow documents self-hosting for custom RF-DETR IDs and a Core ML backend on
Apple Silicon. Its Inference release notes say native Core ML packages have
been built for Roboflow-trained RF-DETR models since July 2025. Because this
specific model page does not promise a particular downloadable package, TASK
008 must inspect provider metadata rather than assume Core ML exists. If it is
available, select and record it explicitly; otherwise use the compatible CPU
package. No CUDA/TensorRT route is allowed on this target.

Primary sources:

- [`inference-models` 0.39.3 package, hashes and provenance](https://pypi.org/project/inference-models/)
- [RF-DETR support, custom IDs, Core ML and self-hosting](https://github.com/roboflow/inference/blob/main/inference_models/docs/models/rfdetr-object-detection.md)
- [Local cache/package behavior](https://inference-models.roboflow.com/how-to/local-packages/)
- [Apple/Core ML release evidence](https://github.com/roboflow/inference/releases/tag/v1.7.3)

## C2 — Official RF-DETR Small COCO contingency (inactive)

### Asset and immutable identity

- Runtime: [`rfdetr==1.11.2`](https://pypi.org/project/rfdetr/1.11.2/)
- Source tag/commit: `1.11.2` /
  `7433d5919d0f7e72cc6cb78663e0a731afd499e0`
- PyPI wheel SHA-256:
  `2f23589567123b59302f1cfa9d14d23630f9f583ee6f3468c5891e33fb103b2a`
- Class/config: `RFDETRSmall`, 512×512 input
- Weight filename: `rf-detr-small.pth`
- Official URL:
  `https://storage.googleapis.com/rfdetr/small_coco/checkpoint_best_regular.pth`
- Published MD5: `fb37061c1af7bace359c91b723a8d5c1`
- HTTP content length checked without downloading: `386045550` bytes

The upstream runtime validates MD5. TASK 008 must additionally calculate and
pin SHA-256 after the approved download; MD5 is retained only to match the
publisher's registry.

### Scope, licensing, and runtime

The checkpoint is trained for COCO detection and exposes the generic
`sports ball` class, not `rim`. Roboflow reports aggregate COCO AP50 72.1 and
AP50:95 53.0, 32.1M parameters, and 3.5 ms TensorRT latency on an NVIDIA T4.
The latency is not transferable to this Mac.

The `rfdetr` package and Apache-designated Small weights are Apache-2.0. COCO
licenses annotations under CC BY 4.0 but does not own the source images; their
individual Flickr terms remain a commercial-use caveat.

PyTorch CPU is the required reference path. Direct MPS behavior must be tested
on the target Mac and must fall back cleanly to CPU if an operation is
unsupported or results diverge. Merely importing the adapter must never
instantiate `RFDETRSmall`, because construction automatically downloads missing
weights.

Primary sources:

- [RF-DETR 1.11.2 model matrix, metrics and license split](https://pypi.org/project/rfdetr/1.11.2/)
- [Pinned weight registry and publisher MD5](https://github.com/roboflow/rf-detr/blob/1.11.2/src/rfdetr/assets/model_weights.py)
- [Pinned Apache-2.0 license](https://github.com/roboflow/rf-detr/blob/1.11.2/LICENSE)
- [COCO official terms source](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/termsofuse.htm)

## Hoop and event fallback

C1 contains a `rim` class, but its reliability on the pilot is unmeasured. C2
has no hoop class. The approved no-weight fallback therefore remains normative:

1. initialize a hoop ROI manually per scene;
2. use a detected `rim` only as a proposal that a human may confirm;
3. propagate/reinitialize the confirmed ROI in later ROI tasks;
4. use ball detections and motion only as candidate evidence;
5. never infer `made` from `ball-in-basket`, motion, or a pass below the ROI
   alone;
6. if recall is insufficient, stop and propose limited ball-box annotation or a
   newly licensed model—do not start training automatically.

## Superseded candidates

The earlier inventory also screened `facebook/detr-resnet-50`, TorchVision
Faster R-CNN ResNet-50 FPN v2, and `yolo11n.pt`. They are not approved or
scheduled for download. RF-DETR replaces them because the user selected this
family and the linked domain model exposes both `ball` and `rim`. Faster R-CNN
still lacked a standalone weight grant, and YOLO11 still required AGPL-3.0
compliance or Enterprise terms.

## Approval required before TASK 008

The only proposed acquisition is C1:

- **C1 domain model:** approve version `basketball-player-detection-3-ycjdo/18`,
  CC BY 4.0 attribution, authenticated one-time package retrieval, and the
  applicable Roboflow account/plan terms. The source video stays local.
No C2 or YOLO acquisition is proposed. Approval of C1 is sufficient to start
TASK 008; every other model remains disabled unless a later measured failure
causes a new decision gate.
