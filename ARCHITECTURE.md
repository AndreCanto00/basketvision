# Architecture

BasketVision is a chain of small stages. Each stage reads files, writes a new
directory and can be run alone, inspected and measured. `basketvision run`
executes the whole chain.

## Pipeline

| Stage | Module | What it does |
|---|---|---|
| `01_hoop_track` | `tracking.hoop_track_run` | follows the rim from manual keyframes with template matching |
| `02_ball_detect` | `tracking.segment_detect` | runs RF-DETR on every frame and measures the camera motion |
| `03_ball_track` | `tracking.ball_track_run` | links ball boxes in camera-compensated coordinates |
| `04_identity_features` * | `players.identity_track_run` | colour, ReID embedding and number reading for each player box |
| `05_player_identities` * | `players.identity_track_run` | tracks players and gives them a team and a number |
| `06_candidates` | `events.shot_candidates_run` | finds the moments with the ball near the rim |
| `07_shots` | `events.shot_rules_run` | decides made, missed, uncertain or not a shot |
| `08_shooters` * | `players.shooter_run` | finds who held the ball before it rose |
| `09_events` | `events.fusion_run` | writes the validated `events.json` |
| `10_evaluation` | `evaluation.run` | compares with manual annotations, when they exist |
| `11_clips`, `12_montage` | `export` | cuts the clips and the highlights video |
| `13_debug` | `export.debug_video` | draws every decision on every frame |

\* only with a confirmed player list.

## Package layout

```text
src/basketvision/
  video/       timeline, decoding, frame sampling, overlay writer
  models/      detector interface, registry, verified weight cache, adapters
  tracking/    rim propagation, camera motion, ball tracker
  players/     team colour, ReID, number reading, identity tracker, shooter
  events/      shot candidates, shot rules, events.json schema
  evaluation/  matching with the annotations and metrics
  export/      clips, montage, debug video
  annotation/  contracts and storage of the human labels
  review/      human corrections, kept apart from the predictions
  pipeline.py  stage order and resume
  cli.py       command line
apps/          Streamlit apps for annotation and review
configs/       one validated YAML file per stage
```

## Design rules

- **Logic is separate from input and output.** `x.py` holds functions on plain
  data and `x_run.py` reads files, decodes video and writes results. The rules
  and the trackers are tested without video or models.
- **Files are the interface.** A stage writes to a temporary directory and
  renames it at the end, so a result is complete or absent. It never overwrites.
- **Inputs are checked.** Each result records the SHA-256 of its inputs, and the
  next stage refuses files that changed. [Data contracts](docs/DATA_CONTRACTS.md)
  describe every format.
- **Runs resume.** `pipeline.py` reuses completed stages and moves an incomplete
  one aside before running it again.
- **Time comes from the video, not from frame numbers.** The recording has a
  variable frame rate, so every frame keeps its real timestamp.
- **Unknown is a value.** A missing rim, ball, team or number is `null` with a
  reason. Interpolated ball positions are marked and never used as evidence.
- **Models are replaceable.** Detectors implement one interface and are chosen in
  `configs/models.yaml`. Weights are pinned by SHA-256 and loaded offline.

## How the main parts work

**Ball.** Phase correlation between frames gives the camera motion. The tracker
links detections in the compensated coordinates, bridges short gaps and separates
static false positives. (D018)

**Shot decision.** Ball positions are measured in rim widths from the rim, so the
rules do not depend on zoom. A shot is made when the ball crosses the rim height
inside the rim and is then seen leaving through the net. If the evidence is
incomplete, the result is uncertain. (D019, D020)

**Player identity.** The tracker matches boxes with position and appearance. The
jersey colour blocks matches between teams, and the ReID distance orders the
candidates of the same team. The jersey number, read only when it is clear,
confirms or corrects who the player is. (D040, D045)

**Shooter.** The rule looks for the final rise of the ball before the shot and for
the player who held it just before. When two players are equally likely, the
shooter stays empty. (D042)

## Runtime

Python 3.11 on Apple Silicon. Inference uses MPS and falls back to CPU; FFmpeg
decodes and encodes the video. The whole recording is one segment held partly in
memory, so a full game would need processing in chunks, which is not implemented.

The `D` numbers refer to the [decision log](DECISIONS.md). The notes written
during development are in [`docs/history/`](docs/history/architecture-notes.md).
