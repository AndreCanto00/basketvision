"""Compare two detectors on the same frames (task 020A).

Pure functions over ``segment_detections.json`` payloads (TASK 012 format),
the approved hoop track (TASK 011) and the ground truth:

* :func:`ball_coverage` — frames with a ball at given confidence floors and
  the longest gap, overall and inside windows, per detector;
* :func:`rim_vs_hoop` — the basketball detector's ``rim`` against the
  user-approved hoop boxes: found / matched / position error, and rim boxes
  where the hoop is marked not visible or unknown;
* :func:`jump_shot_vs_releases` — ``player-jump-shot`` detections around the
  annotated release times and elsewhere.

The hoop track is a human-approved reference propagated between keyframes,
not independent ground truth; ball numbers are label-free proxies.
"""

from __future__ import annotations

import statistics
from typing import Any


def _frames_in(
    payload: dict[str, Any], start: float, end: float
) -> list[dict[str, Any]]:
    return [f for f in payload["frames"] if start <= f["source_time_sec"] <= end]


def _has(frame: dict[str, Any], class_name: str, floor: float) -> bool:
    return any(
        d["class_name"] == class_name and d["detection_confidence"] >= floor
        for d in frame["detections"]
    )


def _longest_gap(frames: list[dict[str, Any]], hits: list[bool]) -> float:
    """Longest time without a hit, measured between frame times."""
    if not frames:
        return 0.0
    longest, last_hit = 0.0, frames[0]["source_time_sec"]
    for frame, hit in zip(frames, hits, strict=True):
        if hit:
            longest = max(longest, frame["source_time_sec"] - last_hit)
            last_hit = frame["source_time_sec"]
    return round(max(longest, frames[-1]["source_time_sec"] - last_hit), 3)


def ball_coverage(
    payload: dict[str, Any],
    ball_class: str,
    floors: tuple[float, ...],
    windows: dict[str, tuple[float, float]],
) -> dict[str, Any]:
    scopes = {"all": (float("-inf"), float("inf")), **windows}
    result: dict[str, Any] = {}
    for name, (start, end) in scopes.items():
        frames = _frames_in(payload, start, end)
        rows = {}
        for floor in floors:
            hits = [_has(f, ball_class, floor) for f in frames]
            rows[f">={floor:g}"] = {
                "frames_with_ball": sum(hits),
                "share": round(sum(hits) / len(frames), 3) if frames else None,
                "longest_gap_sec": _longest_gap(frames, hits),
            }
        multi = sum(
            1
            for f in frames
            if sum(
                1
                for d in f["detections"]
                if d["class_name"] == ball_class
                and d["detection_confidence"] >= floors[-1]
            )
            > 1
        )
        result[name] = {
            "frames": len(frames),
            "floors": rows,
            "multi_ball_frames": multi,
        }
    return result


def _box(value: Any) -> tuple[float, float, float, float]:
    if isinstance(value, dict):
        return (value["x1"], value["y1"], value["x2"], value["y2"])
    return tuple(value)  # type: ignore[return-value]


def _iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _quantiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    ordered = sorted(values)
    return {
        "median": round(statistics.median(ordered), 3),
        "p95": round(
            ordered[min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))], 3
        ),
        "max": round(ordered[-1], 3),
    }


def rim_vs_hoop(
    payload: dict[str, Any],
    hoop_track: dict[str, Any],
    rim_class: str,
    floor: float,
    match_margin: float = 0.25,
) -> dict[str, Any]:
    """Rim detections vs approved hoop boxes on the frames both cover.

    A rim box *matches* when its centre lies inside the hoop box enlarged by
    ``match_margin`` of its width on every side (the hoop box spans rim and net,
    a rim box usually only the ring, so IoU alone would be unfair). Errors are
    centre-x and top-y differences in rim widths.
    """
    hoop = {f["decode_index"]: f for f in hoop_track["frames"]}
    counts = {"hoop_box": 0, "rim_found": 0, "rim_matched": 0, "not_visible": 0,
              "rim_on_not_visible": 0, "unknown": 0, "rim_on_unknown": 0,
              "unmatched_rim_boxes_with_hoop": 0}  # fmt: skip
    dx_err, dy_err, ious = [], [], []
    unknown_times: list[float] = []
    for frame in payload["frames"]:
        h = hoop.get(frame["decode_index"])
        if h is None:
            continue
        rims = [
            _box(d["bbox_xyxy"])
            for d in frame["detections"]
            if d["class_name"] == rim_class and d["detection_confidence"] >= floor
        ]
        status = h["status"]
        if status in ("annotated", "propagated") and h["box"] is not None:
            counts["hoop_box"] += 1
            hb = _box(h["box"])
            width = hb[2] - hb[0]
            pad = match_margin * width
            matched = [
                r
                for r in rims
                if hb[0] - pad <= (r[0] + r[2]) / 2 <= hb[2] + pad
                and hb[1] - pad <= (r[1] + r[3]) / 2 <= hb[3] + pad
            ]
            counts["rim_found"] += bool(rims)
            counts["unmatched_rim_boxes_with_hoop"] += len(rims) - len(matched)
            if matched:
                counts["rim_matched"] += 1
                best = max(matched, key=lambda r: _iou(r, hb))
                dx_err.append(
                    abs((best[0] + best[2]) / 2 - (hb[0] + hb[2]) / 2) / width
                )
                dy_err.append(abs(best[1] - hb[1]) / width)
                ious.append(_iou(best, hb))
        elif status == "not_visible":
            counts["not_visible"] += 1
            counts["rim_on_not_visible"] += bool(rims)
        else:
            counts["unknown"] += 1
            if rims:
                counts["rim_on_unknown"] += 1
                unknown_times.append(frame["source_time_sec"])
    return {
        "floor": floor,
        "match_margin_widths": match_margin,
        **counts,
        "match_rate": round(counts["rim_matched"] / counts["hoop_box"], 3)
        if counts["hoop_box"]
        else None,
        "centre_x_error_widths": _quantiles(dx_err),
        "top_y_error_widths": _quantiles(dy_err),
        "iou_with_hoop_box": _quantiles(ious),
        "rim_on_unknown_times": _spans(unknown_times),
    }


def _spans(times: list[float], gap: float = 0.2) -> list[list[float]]:
    spans: list[list[float]] = []
    for t in times:
        if spans and t - spans[-1][1] <= gap:
            spans[-1][1] = t
        else:
            spans.append([t, t])
    return [[round(a, 3), round(b, 3)] for a, b in spans]


def jump_shot_vs_releases(
    payload: dict[str, Any],
    releases: dict[str, float],
    jump_class: str,
    floor: float,
    half_window_sec: float = 2.0,
) -> dict[str, Any]:
    frames = payload["frames"]
    hits = [f for f in frames if _has(f, jump_class, floor)]
    rows = []
    near: set[int] = set()
    for event_id, release in releases.items():
        inside = [
            f for f in hits if abs(f["source_time_sec"] - release) <= half_window_sec
        ]
        near |= {f["decode_index"] for f in inside}
        best = max(
            inside,
            key=lambda f: max(
                d["detection_confidence"]
                for d in f["detections"]
                if d["class_name"] == jump_class
            ),
            default=None,
        )
        rows.append(
            {
                "event_id": event_id,
                "annotated_release_sec": release,
                "frames_with_jump_shot": len(inside),
                "first_sec": inside[0]["source_time_sec"] if inside else None,
                "last_sec": inside[-1]["source_time_sec"] if inside else None,
                "peak_sec": None if best is None else best["source_time_sec"],
            }
        )
    elsewhere = [f["source_time_sec"] for f in hits if f["decode_index"] not in near]
    return {
        "floor": floor,
        "half_window_sec": half_window_sec,
        "events": rows,
        "frames_elsewhere": len(elsewhere),
        "elsewhere_spans": _spans(elsewhere, gap=0.5),
    }


def frame_alignment(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Both payloads cover exactly the same frames (decode indices)."""
    return [f["decode_index"] for f in a["frames"]] == [
        f["decode_index"] for f in b["frames"]
    ]


def latency_ms(payload: dict[str, Any]) -> float | None:
    values = [f["latency_ms"] for f in payload["frames"] if f.get("latency_ms")]
    return round(statistics.fmean(values), 1) if values else None


__all__ = [
    "ball_coverage",
    "frame_alignment",
    "jump_shot_vs_releases",
    "latency_ms",
    "rim_vs_hoop",
]
