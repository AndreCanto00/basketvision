# Model and weight inventory

Engineering records of source, version and terms, not legal advice.

| Model | Role | Status |
|---|---|---|
| Basketball RF-DETR v13 | ball, players, referees, number boxes | default (D029, D030) |
| RF-DETR Medium (COCO) | ball | kept for comparisons (D012, D030) |
| EasyOCR `english_g2` | jersey numbers | default (D038, D039) |
| SmolVLM jersey reader | jersey numbers | measured, not adopted (D041) |
| OSNet x1.0 SportsMOT | player appearance (ReID) | default, together with the jersey colour (D045) |

The first inventory, with the candidates that were not used, is in
[`docs/history/model-inventory-task-007.md`](history/model-inventory-task-007.md).

## RF-DETR Medium (COCO) — D012 (2026-10-12, TASK 008)

| Field | Value |
|---|---|
| Package | `rfdetr==1.14.1` since D044; acquired with 1.11.2 (PyPI wheel SHA-256 `2f23589567123b59302f1cfa9d14d23630f9f583ee6f3468c5891e33fb103b2a`) |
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
configuration alone.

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

## ReID encoder OSNet x1.0 SportsMOT — D044, D045 (2026-12-26, TASK 032)

| Field | Value |
|---|---|
| Package | `reid==0.1.0`, Apache-2.0 |
| Weights URL | `https://storage.googleapis.com/com-roboflow-marketing/trackers/trackers_reid_finetuned_encoders/reid_sportsmot_osnet_x1_0/weights.safetensors` |
| MD5 | `6a4a7dde75674194a98a851926c06246` (matches the bucket hash) |
| SHA-256 (computed) | `cf7db07ffdc8de6bc98ad26dc40e7df844776688430cd395cb15ae1a5543aa23` |
| Size | 8,823,720 bytes |
| Weights license | **Not stated separately** by the publisher |
| Training data | SportsMOT train split. The `trackers` README lists it as CC BY 4.0; check the dataset's own terms before any commercial use |
| Cache | `models/cache/osnet_x1_0_sportsmot/` (gitignored); runs offline |
