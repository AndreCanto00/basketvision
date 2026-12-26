# Example outputs

Text outputs of the pipeline on the pilot video, with the player stages and ReID
(2026-12-26). The video is not included. Paths are relative to the repository root.

| File | Content |
|---|---|
| `events.json` | 9 events: 4 made, 3 missed, 2 uncertain, with evidence and shooter |
| `events_report.md` | the same events as a readable table |
| `evaluation.md` | comparison with the 9 annotated shots |
| `montage_manifest.json` | the 4 clips in the highlights video and their source times |
| `pipeline.json` | the stages of the run |

Stages marked `reused` came from an earlier run of the same video, so their files
are listed under `artifacts/runs/task_030_run/`.
