# BasketVision

BasketVision finds the made shots in an amateur basketball video, identifies the shooter when the evidence is
clear, and exports clips and a highlights montage. It runs offline on a Mac, and every decision comes with a written reason you can check.

[![CI](https://github.com/AndreCanto00/basketvision/actions/workflows/ci.yml/badge.svg)](https://github.com/AndreCanto00/basketvision/actions/workflows/ci.yml)

[Watch the demo on acantore.com](https://acantore.com/#work) · [Usage](docs/USAGE.md) ·
[Architecture](ARCHITECTURE.md) · [Decisions](DECISIONS.md)

## Results

Measured on one 2:55 recording, compared with manual annotations:

| | Result |
|---|---|
| Made shots | 4 of 4 found, no false positives |
| Missed shots | 5 of 5 detected: 3 classified as missed, 2 as uncertain |
| Shooter's team | 7 of 9 correct, 0 wrong, 2 left empty |
| Shooter's jersey number | 4 of 9 correct, 0 wrong, 5 left empty |

**This is a pilot, not an accuracy estimate.** It is one game with nine shots, and some thresholds were set on
the same video. The next step would be a second game the system has never seen.
[Full report](docs/PILOT_REPORT.md)

![Ball path relative to the rim for the nine shots of the pilot game](docs/images/shots.svg)

The nine shots as the rules see them: observed ball positions relative to the rim. The open circle is the first
position, and breaks are moments when the ball was not detected.

## How it works

```mermaid
flowchart LR
  V[Video] --> D[RF-DETR<br/>ball detection]
  V --> H[Rim position<br/>from a few keyframes]
  D --> T[Ball tracking with<br/>camera compensation]
  T --> C[Moments with the<br/>ball near the rim]
  H --> C
  C --> R[Written rules:<br/>made, missed, uncertain]
  R --> E[events.json<br/>with evidence]
  E --> X[Clips, montage<br/>and review app]
  P[Players: team colour, ReID<br/>and jersey number] --> S[Shooter] --> E
```

## Design choices

- **Rules instead of a trained shot classifier.** With nine labelled shots, a classifier could not be trained or
  judged. Rules give a reason for every decision.
- **Uncertain is an answer.** When the ball is lost at the rim, the shot is marked uncertain instead of guessed.
- **Colour and ReID do different jobs.** Jersey colour separates the teams, a ReID model separates teammates for a
  few seconds, and the jersey number says who the player is.
- **Camera motion is removed first.** The camera pans, so the ball is tracked relative to the court.
- **Models are compared before they are adopted.** A fine-tuned vision-language model read jersey numbers worse
  than EasyOCR and about 135 times slower, so it was dropped.
- **Runs can be reproduced.** Each stage checks its inputs by SHA-256, and an interrupted run resumes.

## Where to look

| To see | Open |
|---|---|
| The rules that decide a shot | [`events/shot_rules.py`](src/basketvision/events/shot_rules.py) |
| Player tracking with colour, ReID and number | [`players/identity_tracker.py`](src/basketvision/players/identity_tracker.py) |
| Stage order and resume | [`pipeline.py`](src/basketvision/pipeline.py) |
| A comparison that changed the design | [Trackers and ReID](docs/history/tasks/032-trackers-reid.md) |
| Real output with evidence | [`events_report.md`](docs/examples/events_report.md) |

## Try it

You need macOS on Apple Silicon, [`uv`](https://docs.astral.sh/uv/) and FFmpeg.

```bash
git clone https://github.com/AndreCanto00/basketvision.git && cd basketvision
uv sync --locked
uv run pytest -q     # 372 tests, about one minute
```

To process a game you need your own video, a few rim keyframes and the model weights. [Usage](docs/USAGE.md)
explains each step. [Example outputs](docs/examples/) from the pilot are included as text.

## Limitations

- The rim must be marked by hand: 40 keyframes for the pilot video.
- The ball is found in about 60% of frames.
- It is slow: about 50 minutes for 2:55 of video on an M4 Pro, before ReID was added. More than half is a check
  of the rim position.
- The player list is confirmed by a person, and a player who is not in it cannot be identified.

## How it was built

I set the goal and the rules, reviewed the labels and approved each step. Claude Code wrote most of the code as
an agent, and its commits name it as co-author. The [task records](docs/history/tasks/) and
[decisions](DECISIONS.md) show what was tried, measured and rejected.

## Licenses

The code is under the [MIT license](LICENSE). Models and videos have their own terms and are not included:

| Asset | Terms |
|---|---|
| RF-DETR code and RF-DETR Medium weights | Apache-2.0 |
| Basketball RF-DETR v13 weights | CC BY 4.0, obtained under the Roboflow Public Plan: internal, non-commercial use |
| OSNet ReID weights (SportsMOT, published by Roboflow) | No license stated for the weights |
| Pilot video | Recorded from a public YouTube video. It belongs to its owner and is not in this repository |

Attribution: "basketball-player-detection-3" by Roboflow (roboflow-jvuqo), Roboflow Universe, CC BY 4.0,
<https://universe.roboflow.com/roboflow-jvuqo/basketball-player-detection-3-ycjdo>.

Details: [models](docs/MODEL_LICENSES.md), [dependencies](docs/DEPENDENCY_LICENSES.md).
