# BasketVision AI

BasketVision is a local, offline proof of concept that finds **made shots** in
a basketball video and exports them as clips and a highlights montage. Every
decision is explicit and auditable: shot windows are found from the ball and
rim positions, classified by written rules (made, missed, uncertain), stored
in a validated `events.json` with evidence and provenance, and evaluated
against manual annotations. The normative requirements live in
[`BasketVision_AI_MVP_Spec.md`](BasketVision_AI_MVP_Spec.md).

**Status (TASK 022):** the MVP runs end to end on the 2:55 pilot recording.
On its 9 annotated shots the default detector finds the 4 made shots with no
false positive and detects all 5 missed shots (3 marked missed, 2 uncertain).
Nine shots from one video are an anecdote, not an accuracy estimate — see
[Limitations](#limitations).

## What it does and does not do

| Does | Does not |
|---|---|
| Ball detection (RF-DETR) and camera-compensated tracking | Team, player or points (always `null`) |
| Rim position propagated from a few manual keyframes per video | Find the rim on its own (rim detections are only proposals, D030) |
| Shot windows, rule-based made / missed / uncertain | Release time (always `null`) |
| `events.json`, metrics against annotations, clips, montage, debug video, review app | Learn or fine-tune anything; send frames off the machine |

## Requirements

- macOS on Apple Silicon (MPS); CPU works but is slower.
- Python 3.11 (selected by `.python-version`) and
  [`uv`](https://docs.astral.sh/uv/) (verified with 0.9.4).
- FFmpeg and `ffprobe` on `PATH` (verified with FFmpeg 8.1).
- About 1.5 GB of disk for the environment and both models.

## Install

```bash
git clone <repository> basketvision && cd basketvision
uv sync --locked
uv run basketvision --help
uv run pytest -q          # 363 tests, about 40 s
```

## Inputs that are not in Git

Videos, annotations and model weights are excluded by `.gitignore` and must be
provided locally:

| Path | What | How to get it |
|---|---|---|
| `data/raw/game.mp4` | source video | your authorized recording |
| `data/annotations/segments.json` | the segment(s) to process | `apps/annotation_app.py` (selection), or copy |
| `data/annotations/hoop_rois.json` | rim keyframes | `apps/hoop_roi_app.py`, or copy |
| `data/annotations/ground_truth.json` | annotated shots (optional, for metrics) | `apps/annotation_app.py`, or copy |
| `data/annotations/roster.json` | the two teams and jersey colours (teams/players extension) | `apps/annotation_app.py`, "Roster delle squadre" |
| `data/annotations/team_crop_labels.json` (+ directory) | ≈ 300 labelled player crops for team evaluation | `players sample-crops`, then `apps/team_crops_app.py` |
| `data/annotations/number_crop_labels.json` (+ directory) | ≈ 200 labelled jersey-number crops for reader evaluation | `players sample-number-crops`, then `apps/number_crops_app.py` |
| `data/annotations/player_list.json` | the user-confirmed player list (team clusters, numbers) | `players enrol`, then confirmation |
| `data/annotations/identity_crop_labels.json` (+ directory) | ≈ 300 crops of 30-175 s with team + number | `players sample-identity-crops`, then `apps/identity_crops_app.py` |
| `data/annotations/shooter_drafts.json` | Claude's draft shooter per shot (not ground truth) | written in TASK 025 |
| `models/cache/` | verified model weights | `basketvision models fetch` (below) |

## Models

Both detectors run offline once cached; each download is verified against
the SHA-256 pinned in `configs/models.yaml` and records a `provenance.json`.

```bash
# RF-DETR Medium (COCO), Apache-2.0, ~405 MB — used for comparisons
uv run basketvision models fetch rfdetr_medium_coco --accept-license

# Basketball RF-DETR v13 (Roboflow Universe), CC BY 4.0, ~134 MB — the default.
# Needs a Roboflow API key, passed only to this command through the
# environment (here read from the macOS Keychain; it is never written to disk).
ROBOFLOW_API_KEY=$(security find-generic-password -s basketvision-roboflow -w) \
  uv run basketvision models fetch basketball_rfdetr_v13 --accept-license

uv run basketvision models list
```

To store a key in the Keychain once:
`security add-generic-password -s basketvision-roboflow -a "$USER" -w`
(it prompts for the key).

## Run the whole flow

**1. Prepare the inputs** (skip any step whose file you already have):

```bash
uv run basketvision video inspect data/raw/game.mp4 --out artifacts/runs/probe/
uv run basketvision video frames data/raw/game.mp4 --every-sec 30 --out artifacts/runs/frames/
uv run streamlit run apps/annotation_app.py   # choose the segment(s)
uv run basketvision video extract data/raw/game.mp4 \
  --segments data/annotations/segments.json --out data/segments/
uv run streamlit run apps/hoop_roi_app.py     # mark the rim at a few keyframes
uv run streamlit run apps/annotation_app.py   # optional: annotate shots
```

Standard mode requires three non-overlapping 2–5 minute segments; the
approved short-video pilot mode (used for the 2:55 recording) takes exactly one
1–5 minute segment.

**2. Run every stage with one command:**

```bash
uv run basketvision run --out artifacts/runs/my_run
```

Defaults: `data/raw/game.mp4`, `segment_01`, the files above, the basketball
detector (`configs/ball_tracking.yaml`). Useful options: `--no-ground-truth`
(no metrics), `--ball-config configs/ball_tracking_coco.yaml` (COCO detector),
`--device cpu`, `--no-videos` (skip overlay and debug videos), `--segment ID`.

**Shooters (teams/players extension, TASK 030):** add
`--enrolment artifacts/runs/<enrol run> --player-list data/annotations/player_list.json`
(the output of `players enrol` and the player list you confirmed for it,
TASK 027). The run then adds the player stages and writes `events.json` 1.1
with the shooter of each shot (team and jersey number when observed, null
otherwise) and the made baskets per team in the events report.

The run writes one numbered directory per stage and a `pipeline.json`:

```
artifacts/runs/my_run/
  01_hoop_track/     hoop_track.json, report, timeline, overlay video
  02_ball_detect/    segment_detections.json (every frame, raw boxes)
  03_ball_track/     ball_tracks.json, report, overlay video
  04_identity_features/  colour + number reading per detection (with players)
  05_player_identities/  identities.json, tracked_points.json (with players)
  06_candidates/     candidates.json, one clip per candidate
  07_shots/          shots.json (decision + reasons per candidate)
  08_shooters/       shooters.json, shooters.jpg (with players)
  09_events/         events.json, report.md, discarded_candidates.json
  10_evaluation/     evaluation.json, evaluation.md (with a ground truth)
  11_clips/          made/, review/ (uncertain), debug_missed/
  12_montage/        highlights.mp4
  13_debug/          debug_segment_01.mp4 (every frame annotated)
  pipeline.json      stages run or reused, inputs, outputs
```

**Resume:** if a stage fails or is interrupted, fix the cause and run the same
command again. Completed stages are reused; an incomplete stage directory is
renamed `<stage>.failed-<time>` and recomputed. Downstream stages verify their
inputs by SHA-256. To recompute everything, use a new `--out`. Run
directories written before TASK 030 used other stage numbers (`04_candidates`
… `10_debug`) and are not resumed.

On the pilot video (2:55, 5,910 frames, M-series Mac) a full run takes about
40 minutes, most of it the rim leave-one-out check (≈ 27 min) and detection
(≈ 7 min with the basketball model).

**3. Review:**

```bash
open artifacts/runs/my_run/12_montage/highlights.mp4
BASKETVISION_EVENTS_PATH=artifacts/runs/my_run/09_events/events.json \
  uv run streamlit run apps/review_app.py
```

The review app plays each event and saves confirmations, corrections and
missing shots to `reviewed_events.json`; `events.json` is never modified.
With shooters it shows the predicted shooter, lets you correct its team and
number, and counts made baskets per team in the reviewed view.

Example outputs (text only, no video) from the pilot run are in
[`docs/examples/`](docs/examples/).

## Individual stages

`basketvision run` chains these commands, which can also be run one by one
(each refuses to overwrite its output directory):

| Command | Config | Output |
|---|---|---|
| `hoop track --segment ID` | `hoop_tracking.yaml` | rim box per frame, or `unknown` with a reason |
| `ball detect --segment ID` | `ball_tracking.yaml` (`detection`) | detections and camera motion per frame |
| `ball track --detections …` | `ball_tracking.yaml` (`tracking`) | ball tracks, short gaps interpolated, static false positives separated |
| `shots candidates --hoop-track … --ball-tracks …` | `shot_candidates.yaml` | time windows with the ball near the rim |
| `shots classify --candidates … --hoop-track … --ball-tracks …` | `shot_rules.yaml` | made / missed / uncertain / not a shot, with reason codes |
| `events fuse --shots …` | `event_fusion.yaml` | validated `events.json` |
| `evaluate --pred … --gt …` | `evaluation.yaml` | precision, recall, F1, time errors, confusion |
| `export clips --events …` | `clips.yaml` | one clip per made (and uncertain / missed) event |
| `export montage --events …` | `montage.yaml` | `highlights.mp4` |
| `export debug-video --events …` | — | annotated video of every frame |
| `players probe` | `player_probe.yaml` | label-free player / referee / jersey-number statistics and crop sheets (TASK 024) |
| `players sample-crops --probe …` | — | player crops and an empty `team_crop_labels.json` (TASK 025) |
| `players track --probe …` | `player_tracking.yaml` | player tracks in the shot windows (appearance tracker or ByteTrack, camera-compensated) and overlay video (TASK 026) |
| `players sample-number-crops --probe …` | — | jersey-number crops and an empty `number_crop_labels.json` (TASK 028) |
| `players read-numbers --probe … [--tracks …]` | `number_reading.yaml` | EasyOCR reading of the labelled number crops, single and temporal vote (TASK 028) |
| `players probe --config configs/player_detections.yaml` | `player_detections.yaml` | v13 player / referee / number boxes on every frame (TASK 027) |
| `players track --whole-video --probe …` | `player_tracking.yaml` | fragments on the whole video (TASK 027) |
| `players enrol --probe … --tracks …` | `player_identity.yaml` | fragment features, team clusters, player-list proposal from 0-30 s (TASK 027) |
| `players sample-identity-crops --probe …` | — | player crops of 30-175 s and an empty `identity_crop_labels.json` (TASK 027) |
| `players identify --enrolment … --tracks …` | `player_identity.yaml` | team + number identities, crop and shooter checks, overlay video (TASK 027) |
| `players identity-features --probe …` | `identity_tracking.yaml` | colour, number reading and camera offset of every detection (D040) |
| `players track-identities --features … --enrolment …` | `identity_tracking.yaml` | tracking with the number in the loop, crop and shooter checks, `tracked_points.json`, overlay video (D040) |
| `players attribute-shooters --shots … --ball-tracks … --identities …` | `shooter_attribution.yaml` | shooter of each classified shot, evidence sheet, check against annotated shooters (TASK 029) |

Other commands: `video inspect | frames | extract`, `models list | fetch |
predict | benchmark`, `hoop render`. Run any command with `--help`.

## Limitations

- **Evidence is small:** 9 shots (4 made) from one 2:55 recording with one
  camera. Rule thresholds were set on the first 2 shots; the other 7 were the
  first independent check.
- **Manual rim keyframes:** 40 for the 2:55 pilot video. The basketball model's rim detections help draft them but are
  not reliable alone (median confidence 0.23).
- **Ball detection gaps:** the ball is found in ~60% of frames; shots where
  it is lost at the rim become `uncertain`, not guessed.
- **Timing:** event times are anchored at the observed rim crossing or the
  closest approach; release time is not estimated. Annotations at whole
  seconds limit the timing check to about ±0.5 s.
- **Scale:** the whole video runs as one segment (D031); longer games need
  chunking. There is no resume inside a stage.
- **Speed:** ≈ 67 ms per frame for detection on MPS; the rim leave-one-out
  check repeats the propagation once per keyframe and dominates the run time.
- No team, player, points, or score-bug reading yet. The teams/players
  extension (D027, D033) has its contracts in place (TASK 023): roster,
  ground truth 1.1, `events.json` 1.1 with a `shooter`; nothing produces
  shooters yet.

## Licenses and assets

| Asset | License | Notes |
|---|---|---|
| Project code | see repository | — |
| RF-DETR code (`rfdetr` 1.11.2, `inference-models` 0.39.3) | Apache-2.0 | `docs/DEPENDENCY_LICENSES.md` |
| `supervision` 0.30.9 (ByteTrack) | MIT | `<0.31`: ByteTrack is removed in 0.31 (D036) |
| RF-DETR Medium COCO weights | Apache-2.0 | trained on COCO, whose images carry their own rights caveat |
| Basketball RF-DETR v13 weights | CC BY 4.0 | attribution required; acquired under the Roboflow Public Plan (internal, non-commercial use) |
| Source video, annotations | owner's | never committed |

Attribution: "basketball-player-detection-3" by Roboflow (roboflow-jvuqo),
Roboflow Universe, CC BY 4.0 —
<https://universe.roboflow.com/roboflow-jvuqo/basketball-player-detection-3-ycjdo>.

Full records: [`docs/MODEL_LICENSES.md`](docs/MODEL_LICENSES.md),
[`docs/DEPENDENCY_LICENSES.md`](docs/DEPENDENCY_LICENSES.md).

## Project records

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — modules and boundaries.
- [`DECISIONS.md`](DECISIONS.md) — accepted decisions (D001–D036).
- [`PROGRESS.md`](PROGRESS.md) — status of every task and future work.
- [`docs/DATA_CONTRACTS.md`](docs/DATA_CONTRACTS.md) — JSON contracts.
- [`docs/TASKS/`](docs/TASKS/) — one record per task with its evidence;
  [`020-decision-report.md`](docs/TASKS/020-decision-report.md) is the decision
  gate, [`021-whole-video-run.md`](docs/TASKS/021-whole-video-run.md) the
  whole-video results, [`022-packaging-handoff.md`](docs/TASKS/022-packaging-handoff.md)
  the handoff and its clean-checkout check.
