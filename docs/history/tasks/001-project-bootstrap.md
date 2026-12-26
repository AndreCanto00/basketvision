# TASK 001 — Bootstrap repository and environment

## Scope

Create the minimal reproducible Python project required by the normative
specification: `uv` packaging and lockfile, `src/` layout, a console entrypoint
with `--help`, basic logging, `.gitignore`, unit tests, and initial project
documentation.

## Acceptance criteria

- `uv sync --locked` succeeds.
- `uv run basketvision --help` exits successfully and documents the bootstrap
  options.
- `uv run pytest tests/unit -q` passes.
- Video analysis, model assets, and later-task components are absent.
- Heavy or sensitive runtime directories are excluded from version control.

## Implementation notes

- The runtime CLI uses only Python's `argparse` and `logging` modules.
- Python 3.11 is selected for the local `uv` environment.
- `pytest` is the only development dependency.
- Runtime directories are listed in `.gitignore` but are not created merely as
  placeholders.

## Evidence

Verified on 2026-10-12 with uv 0.9.4 and CPython 3.11.9:

| Command | Result |
|---|---|
| `uv sync --locked` | PASS — exit 0; project and locked development dependencies installed |
| `uv run basketvision --help` | PASS — exit 0; usage, version, and verbosity options shown |
| `uv run pytest tests/unit -q` | PASS — exit 0; 5 tests passed in 0.01 seconds |

No media, model weights, model metadata, inference outputs, or other runtime
artifacts were generated. The local `.venv` and test caches are ignored.

## Checkpoint

TASK 001 is complete and awaiting explicit user approval. TASK 002 has not been
started.
