# BasketVision — instructions for coding agents

Local, offline proof of concept that finds made basketball shots in a video.
The MVP and the teams/players extension are complete. Results, limits and the
recommended next step are in [`docs/PILOT_REPORT.md`](docs/PILOT_REPORT.md); the
specs, the progress log and the task records are in `docs/history/`.

## Read first

`docs/history/BasketVision_AI_MVP_Spec.md` (normative) and
`docs/history/SPEC_EXTENSION_TEAMS_PLAYERS.md`, `README.md`, `ARCHITECTURE.md`,
`DECISIONS.md`, `docs/history/PROGRESS.md` (its "Current checkpoint" says where
work stands), and the record of the last task in `docs/history/tasks/`.

## Working rules (from the user and the spec)

- **Communicate with the user in Italian.** Code, docs and commits are in English
  (the two spec files are in Italian).
- **One atomic task at a time.** Finish with tests, updated docs
  (`docs/history/PROGRESS.md`, `DECISIONS.md` when a decision is made, `docs/history/tasks/<id>-*.md`),
  the report format of spec §10, then **stop and ask for approval**. GATE tasks need an
  explicit user decision.
- **No new model, library, dataset or network access without a proposal** that
  records source, version, code license and, separately, weights license and
  commercial terms. Add per-asset records to `docs/MODEL_LICENSES.md` /
  `docs/DEPENDENCY_LICENSES.md`.
- **No fine-tuning without explicit approval. No invented metrics or timestamps:**
  unknown values are `null`; small samples are reported as anecdotes.
- **Never commit** videos, annotations (`data/`), weights (`models/cache/`),
  run artifacts (`artifacts/runs|exports|benchmarks`) or credentials.
- **Secrets:** the Roboflow API key lives only in the macOS Keychain item
  `basketvision-roboflow`. Pass it to a single process as an environment variable,
  e.g. `ROBOFLOW_API_KEY=$(security find-generic-password -s basketvision-roboflow -w) uv run …`.
  Never print it, write it to a file or log, or put it in a command's output.
- **Predictions are never edited in place:** human corrections go to
  `reviewed_events.json` (or another separate file bound by SHA-256).
- Fix the project environment rather than isolating tools in side environments
  (user instruction, D028).
- Commit at the end of each task (and for self-contained fixes), with the
  attribution lines the harness provides.

## Commands

```bash
uv sync --locked
uv run pytest -q                      # 372 tests, ~60 s
uv run ruff check src tests apps && uv run ruff format --check src tests
uv run basketvision run --out artifacts/runs/<name>   # whole pipeline, resumable
uv run streamlit run apps/annotation_app.py           # segments, ground truth, roster
uv run streamlit run apps/hoop_roi_app.py             # rim keyframes
uv run streamlit run apps/team_crops_app.py           # team labels of player crops
uv run streamlit run apps/number_crops_app.py         # jersey-number labels of number crops
uv run streamlit run apps/identity_crops_app.py       # team + number labels of player crops
BASKETVISION_EVENTS_PATH=<events.json> uv run streamlit run apps/review_app.py
```

## Data and state (local, gitignored)

- `data/raw/game.mp4` — 2:55, 2204×1484, ≈ 33 fps VFR (5,910 frames); game picture
  inside `x 115–2089, y 109–1220`.
- `data/annotations/segments.json` — one pilot segment `segment_01`, 0–175.18 s.
- `data/annotations/hoop_rois.json` — 40 rim keyframes (user-approved).
- `data/annotations/ground_truth.json` — 9 shots (4 made, 5 missed), whole seconds,
  review complete. Backups in `data/annotations/backup_20261013_before_whole_video/`.
- `data/annotations/roster.json` — Squadra A (`team_a`, white/red) and Squadra B
  (`team_b`, dark blue/yellow), no players (the user has no roster, D035).
- `ground_truth.json` is schema 1.1: shooter team and number reviewed for all 9
  shots. `team_crop_labels.json` + `team_crop_labels/` — 300 crops, reviewed and
  complete. `shooter_drafts.json` — Claude's drafts (kept for audit, not ground
  truth). `number_crop_labels.json` + `number_crop_labels/` — 200
  jersey-number crops, reviewed and complete (TASK 028). `player_list.json` —
  the confirmed player list (TASK 027). `identity_crop_labels.json` +
  `identity_crop_labels/` — 300 crops of 30-175 s, reviewed and complete.
- `models/cache/` — `rfdetr_medium_coco`, `basketball_rfdetr_v13` (default) and
  `easyocr_english_g2` (hard link of `~/.EasyOCR/model/english_g2.pth`, D038),
  plus `osnet_x1_0_sportsmot` (ReID, D045), verified by SHA-256; refetch all but EasyOCR with
  `basketvision models fetch <key> --accept-license`.
- Reference results: `artifacts/runs/task_021_*` and `artifacts/exports/task_021_*`;
  with ReID, the current default: `artifacts/runs/demo_run/`;
  with shooters, colour only: `artifacts/runs/task_030_run/` (`run --enrolment
  artifacts/runs/task_027_enrolment --player-list data/annotations/player_list.json`).

## Pitfalls seen in this repository

- Shell is zsh on macOS: BSD `sed` (`sed -i ''`, no `\b`), no `timeout`, and
  `$var` holding several words is not split (use `${=var}`).
- Disk space is tight (≈ 10 GB free on 2026-10-13); prefer hard links to copying the
  800 MB video.
- Frame times carry 6 decimals; round interval bounds **before** selecting frames.
- `iter_frames` yields frames in decode order; sort by time before pairing with labels.
- Streamlit `st.video` on files > 60 MB uses a light proxy copy
  (`data/segments/player/`).
- `hoop track` on the whole video takes ≈ 27 min (leave-one-out check); detection
  ≈ 7 min with the basketball model on MPS.
- `inference-models` reads `INFERENCE_HOME` at import time; the fetch command sets it
  before importing.
