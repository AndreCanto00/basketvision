# Task 022 — Packaging and handoff

## Authorization

The user asked to proceed with TASK 022 on 2026-10-13 ("Procedi con task 22"),
after the TASK 021 results.

## Done

1. **End-to-end command** `basketvision run` (`src/basketvision/pipeline.py`,
   D032): all stages into numbered directories of one run directory,
   evaluation only with a ground truth, `pipeline.json` summary. Per-stage
   resume: completed stages are reused, an incomplete stage directory is moved
   to `<stage>.failed-<UTC time>` and recomputed (D031). Options:
   `--no-ground-truth`, `--ball-config`, `--config-dir`, `--device`,
   `--no-videos`, `--no-missed-clips`, `--segment`.
2. **Reproducible model acquisition:** `models fetch` now handles the
   Roboflow package (`src/basketvision/models/roboflow_fetch.py`): key only
   from `ROBOFLOW_API_KEY`, pinned `provider_package_id`, size/MD5/SHA-256
   checks, provenance without the key, provider errors redacted.
3. **README** rewritten for handoff: scope, requirements, install, inputs not
   in Git, models, the flow, run layout, resume, review, stage reference,
   limitations, licenses and attribution. **ARCHITECTURE** gains the pipeline
   diagram; **MODEL_LICENSES** the acquisition command.
4. **Example outputs** (text only) in `docs/examples/`.
5. **Handoff for the next phase:** `CLAUDE.md` (rules, commands, data state,
   pitfalls; read automatically by a new Claude Code session) and
   `docs/history/SPEC_EXTENSION_TEAMS_PLAYERS.md` (TASK 023–031 plan for teams and
   players, with the first message for the next agent).

## Tests

- 248 pass (new: `tests/unit/test_roboflow_fetch.py`, 3 tests;
  `tests/integration/test_pipeline_run.py`, 2 tests — full chain with a fake
  detector on a synthetic video, resume after an interrupted stage, missing
  input refused). Ruff check and format clean.

## Clean-checkout check (DoD)

In a fresh clone of commit `e9f9dd8` in a temporary directory, with only the
video (hard link) and the three annotation files copied in:

| Step | Result |
|---|---|
| `uv sync --locked` | ok, 1 s (uv cache) |
| `models fetch rfdetr_medium_coco --accept-license` | downloaded and verified, 20 s |
| `ROBOFLOW_API_KEY=… models fetch basketball_rfdetr_v13 --accept-license` | downloaded, SHA-256 `b736b3d8…2668` matches the pin, 57 s |
| API key in files | not found in `models/`, `artifacts/` or the log |
| `pytest -q` | 248 passed |
| `basketvision run --out artifacts/runs/repro` | all 10 stages, 42.5 min (hoop 27.0, detection 7.7, debug video 1.7) |

**Outputs identical to TASK 021:** the same 9 events with the same states and
anchor times (to the millisecond); made TP 4 / FP 0 / FN 0; same 4 made, 2
review and 3 missed clips; `highlights.mp4` 28.0 s.

## Limits

- Reproduction needs the user's video, the three annotation files (or redoing
  them in the apps), a Roboflow API key and network access once.
- The run is slow (≈ 43 min for 2:55), dominated by the hoop leave-one-out
  check; detection runs at ≈ 78 ms/frame in this run.
- `docs/examples/evaluation.md` contains the annotated shot times (whole
  seconds) as a light summary; the annotation files themselves stay
  uncommitted.
- No chunking for long games (D031).
