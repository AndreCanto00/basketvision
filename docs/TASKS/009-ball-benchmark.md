# TASK 009 — Ball detector benchmark (label-free)

## Authorization and scope

Approved by the user on 2026-10-12 with the instruction to show results now,
**without** manual ball-box annotation. Following the spec ("do not invent
detection metrics; document a qualitative evaluation until annotation"), no
precision, recall, or false-positive rate is reported. Instead the task
measures label-free proxies, cost, and produces visual evidence.

Single detector (D012): RF-DETR Medium COCO, class `sports ball`. Compared
variants of the same weights:

| Variant | Region fed to the model | Model input |
|---|---|---|
| `full_576` | whole 2204×1484 screen recording | 576×576 (native) |
| `crop_576` | game picture 1974×1111 (`content_roi`) | 576×576 |
| `crop_704x1248` | game picture 1974×1111 | 704×1248 (≈16:9) |

`content_roi` (x 115–2089, y 109–1220) was measured as the region with
non-zero temporal pixel variance over 51 frames across the source.

## Implementation

- `basketvision models benchmark --config configs/benchmark.yaml --out DIR`.
- `video/decode.py`: streams selected frames as RGB arrays from one FFmpeg
  process, using the PTS timeline and a balanced `between/eq` select
  expression; no intermediate JPEGs.
- `models/analysis.py` (pure, unit-tested proxies):
  - confidence bands: frames with ≥1 ball per threshold;
  - multi-ball excess: a frame with k ball boxes holds at least k−1 wrong ones
    (assuming one game ball) — a lower bound only;
  - static clusters: boxes staying in place (IoU ≥ 0.5, drift ≤ 20 px) for
    ≥ 2 s and present in ≥ 50 % of the frames they span — likely scene objects,
    but a ball held still also qualifies;
  - shot-window coverage around the two annotated events, excluding static
    boxes, at native rate and emulated 10/15/30 fps;
  - sampling emulation re-uses native-rate results (no extra inference).
- `models/benchmark.py`: one decode pass feeds all variants; overlay MP4 per
  variant; zoomed crop sheets by confidence band and of static clusters;
  `benchmark.json`, raw `detections_by_variant.json`, Markdown report
  (re-renderable with `render_report`).
- Adapter/config: optional `input_shape`; `read_frame_timeline` made public.

The first full run exposed that a moving object revisiting the same position
(in the synthetic test: a periodic fake ball; in reality e.g. a dribble) could
be labelled static; the fill-ratio rule was added and the benchmark re-run.

## Commands

```bash
uv run ruff check src apps tests
uv run pytest -q
uv run basketvision models benchmark --out artifacts/benchmarks/task_009_label_free/
```

## Results — 2026-10-12 (MPS, 9.5 min wall, peak RSS 2.0 GB)

Frames: 351 coverage frames (every 0.5 s, whole 175 s) and all 1,996 native
frames of `segment_01` (4–64 s, ≈33.3 fps).

### Cost

| Variant | MPS mean / p95 | CPU mean (20 frames) |
|---|---|---|
| `full_576` | 45 / 48 ms | 116 ms |
| `crop_576` | 44 / 46 ms | 115 ms |
| `crop_704x1248` | 95 / 98 ms | 282 ms |

### Frames with a ball box

| Variant | Whole video ≥0.3 | ≥0.5 | Dense segment ≥0.3 | ≥0.5 |
|---|---|---|---|---|
| `full_576` | 41 % | 22 % | 35 % | 21 % |
| `crop_576` | 44 % | 30 % | 41 % | 28 % |
| `crop_704x1248` | 56 % | 40 % | 62 % | 39 % |

### False-positive indicators (lower bounds / candidates)

| Variant | Whole video: multi-ball excess / static share | Dense: multi-ball excess / static share |
|---|---|---|
| `full_576` | 19 % / 17 % (13 clusters) | 10 % / 0 % |
| `crop_576` | 11 % / 5 % (4 clusters) | 6 % / 3 % |
| `crop_704x1248` | 13 % / 6 % (4 clusters) | 17 % / 14 % |

### Annotated shots (non-static ball box ≥0.3, native rate)

| Event | `full_576` | `crop_576` | `crop_704x1248` |
|---|---|---|---|
| made, 17.5–20.0 s | 50 %, longest gap 0.88 s | 55 %, 0.95 s | 66 %, 0.38 s |
| missed, 41.5–45.0 s | 21 %, 1.43 s | 35 %, 1.20 s | 49 %, 0.67 s |

Emulated rates for `crop_704x1248`: longest gap on the made shot 0.38 s at
30 fps, 0.40 s at 15 fps, 0.68 s at 10 fps; on the missed shot 0.70 s at 10,
15 and 30 fps.

### Visual review (qualitative, small samples)

- Static clusters, full frame: mostly reddish parquet marks near the bottom
  edge and the red progress-bar dot of the screen-recorded player (outside the
  crop); two clusters are real balls held still (0–2 s, 136–138 s).
- Static clusters, `crop_704x1248`: a yellow object on the bench (34–40 s,
  59–62 s, 126–128 s) that only the higher resolution picks up repeatedly.
- `crop_576` crop sheet, 6 crops per band: ≥0.5 → 12/12 look like the ball
  (including near the rim at 123 s); 0.3–0.5 → about half, the rest being a
  hand, a shoe, and the **mouse cursor** of the screen recording (0.0 s,
  0.41); <0.3 → almost all non-balls (shoes, socks, objects).
- Overlay video `crop_704x1248`, made shot: the ball is boxed in the shooter's
  hands at 18.17 s and at release ≈18.5 s (the annotation says 18.0 s at 1 s
  resolution).

These spot checks use 6 crops per band and are not a precision estimate.

## Interpretation and recommendation (requires approval)

1. **Crop the game picture** (`content_roi`) — no cost, removes the player UI
   and most parquet-mark clusters, and finds the ball in more frames than the
   full frame at every threshold.
2. **`crop_704x1248` for the shot-relevant tracking input**: it most
   increases ball presence around both annotated shots and halves the longest
   gap (0.38 s vs ≈0.9 s on the made shot), which matters for TASK 012 gap
   handling; it costs ≈95 ms/frame on MPS (≈4 min for the 175 s source at
   15 fps) and adds static and multi-ball false positives, which tracking and
   static-object suppression must absorb.
3. **Confidence**: treat ≥0.5 as confident ball evidence and 0.3–0.5 as
   candidates that need temporal confirmation; ignore <0.3 by default.
4. **Sampling**: 15 fps loses almost nothing versus 30 fps around shots; 10 fps
   lengthens gaps on the made shot. This supports D007's 15 fps coarse rate.

Not applied yet: `configs/models.yaml` keeps its defaults until the user
approves a choice.

## Artifacts

`artifacts/benchmarks/task_009_label_free/` (34 MB, gitignored):
`benchmark_report.md`, `benchmark.json`, `detections_by_variant.json`,
`videos/{full_576,crop_576,crop_704x1248}_segment_01.mp4`,
`sheets/*_ball_crops_by_confidence.jpg`, `sheets/*_static_clusters.jpg`.

## Limits

- No ball boxes: every number is a proxy; real precision/recall need a small
  labelled sample.
- One 175 s screen recording, one dense segment, two annotated shots with 1 s
  timestamp resolution.
- Shot-window coverage counts any non-static ball box, not necessarily the
  shot ball.
- Static-cluster and multi-ball heuristics can mislabel a ball held still or a
  second real ball.
- Overlay MP4 timing is nominal (constant rate); each frame's header carries
  the real PTS time.

## Approval and application

The user confirmed the recommendation on 2026-10-12 (D015):
`configs/models.yaml` now uses input 704×1248, floor 0.3 and confident ≥0.5;
`models predict --roi` applies the game-area crop. `configs/benchmark.yaml`
pins its own 0.15 floor and explicit 576×576 variants, verified to reproduce
the previous native-size results exactly (4/4 frames). A verification run
(`artifacts/runs/task_009_approved_predict/`) found a ball ≥0.3 in 199/351
whole-source frames at ≈98 ms per frame on MPS.

## Status

COMPLETED and APPROVED.
