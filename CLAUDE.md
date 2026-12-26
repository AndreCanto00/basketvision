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

Local data, labels and reference runs are described in `CLAUDE.local.md`, which is
not in Git.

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
