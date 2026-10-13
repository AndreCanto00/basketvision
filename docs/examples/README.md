# Example outputs (pilot run)

Text outputs of `basketvision run --out artifacts/runs/repro` from a clean
checkout on 2026-10-13 (TASK 022), basketball detector, whole 2:55 pilot video.
No video is included; paths are relative to the repository root of that run.

| File | Stage |
|---|---|
| `pipeline.json` | stages run and their duration (s) |
| `events.json` | 9 events: 4 made, 3 missed, 2 uncertain (schema in `docs/DATA_CONTRACTS.md`) |
| `events_report.md` | human-readable event list |
| `evaluation.md` | matching against the 9 annotated shots |
| `montage_manifest.json` | the 4 made windows in `highlights.mp4` (28.0 s) with the source ↔ output time map |
