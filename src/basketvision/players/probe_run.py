"""Run the player and jersey-number probe (TASK 024) and write its outputs.

One FFmpeg decode feeds the basketball detector (player classes, referees,
numbers) on the probe frames; a second decode reads only the frames whose
crops go into the contact sheets. Outputs, in a new directory:
``player_probe.json``, ``report.md``, ``players.jpg``, ``numbers.jpg`` and
``numbers_by_shot.jpg``. Label-free: no precision, recall or accuracy.
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import ValidationError

from basketvision.annotation.schema import GroundTruthManifest
from basketvision.errors import BasketVisionError
from basketvision.models.base import DetectorAdapter
from basketvision.models.run import _mps_allocated_bytes, _peak_rss_bytes
from basketvision.players.probe import (
    ALL_FRAMES,
    NUMBER_CLASS,
    SHOT_WINDOWS,
    WHOLE_VIDEO,
    PlayerProbeConfig,
    box_size,
    is_player,
    load_player_probe_config,
    quantiles,
    select_probe_frames,
    shot_windows,
    summarize,
)
from basketvision.utils.files import sha256_file
from basketvision.video.decode import iter_frames
from basketvision.video.metadata import inspect_video
from basketvision.video.sampling import read_frame_timeline

DISCLAIMER = (
    "Label-free probe: counts and sizes of what the detector reports. No box is "
    "verified against annotations, so nothing here is precision, recall or "
    "reading accuracy."
)
SHEET_WIDTH_PX = 1600
LABEL_HEIGHT_PX = 22


class PlayerProbeError(BasketVisionError):
    """Raised when the player probe cannot run."""


# --- crop selection and contact sheets ---------------------------------------


def evenly_by_height(items: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """``count`` items spread evenly over the sorted box heights."""
    ordered = sorted(items, key=lambda c: (box_size(c["bbox_xyxy"])[1], c["key"]))
    if len(ordered) <= count:
        return ordered
    step = (len(ordered) - 1) / (count - 1) if count > 1 else 0
    return [ordered[round(i * step)] for i in range(count)]


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def compose_sheet(
    tiles: list[tuple[Image.Image, str]], *, tile_height_px: int, title: str
) -> Image.Image:
    """Pack labelled tiles (same height) into rows of at most SHEET_WIDTH_PX."""
    font = _font(14)
    gap = 6
    rows: list[list[tuple[Image.Image, str]]] = [[]]
    width = 0
    for image, label in tiles:
        tile_width = max(image.width, 9 * len(label))
        if rows[-1] and width + tile_width + gap > SHEET_WIDTH_PX:
            rows.append([])
            width = 0
        rows[-1].append((image, label))
        width += tile_width + gap
    title_height = 30
    row_height = tile_height_px + LABEL_HEIGHT_PX + gap
    sheet = Image.new(
        "RGB",
        (SHEET_WIDTH_PX, title_height + max(1, len(rows)) * row_height),
        color=(20, 20, 20),
    )
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), title, fill="white", font=_font(16))
    y = title_height
    for row in rows:
        x = 0
        for image, label in row:
            sheet.paste(image, (x, y))
            draw.text((x + 2, y + tile_height_px + 3), label, fill="white", font=font)
            x += max(image.width, 9 * len(label)) + gap
        y += row_height
    return sheet


def crop_tile(
    frame: np.ndarray, box: list[int], tile_height_px: int, margin: float = 0.1
) -> Image.Image:
    """Source-pixel crop (with a small margin) resized to a fixed height."""
    x1, y1, x2, y2 = box
    mx, my = round((x2 - x1) * margin), round((y2 - y1) * margin)
    height, width = frame.shape[:2]
    crop = frame[
        max(0, y1 - my) : min(height, y2 + my), max(0, x1 - mx) : min(width, x2 + mx)
    ]
    image = Image.fromarray(np.ascontiguousarray(crop))
    scale = tile_height_px / image.height
    return image.resize(
        (max(1, round(image.width * scale)), tile_height_px),
        resample=Image.Resampling.LANCZOS,
    )


def _candidates(
    records: list[dict[str, Any]], *, wanted: Callable[[str], bool], floor: float
) -> list[dict[str, Any]]:
    return [
        {
            "key": (record["decode_index"], index),
            "decode_index": record["decode_index"],
            "source_time_sec": record["source_time_sec"],
            "shot_event_id": record["shot_event_id"],
            "class_name": detection["class_name"],
            "detection_confidence": detection["detection_confidence"],
            "bbox_xyxy": detection["bbox_xyxy"],
        }
        for record in records
        for index, detection in enumerate(record["detections"])
        if wanted(detection["class_name"])
        and detection["detection_confidence"] >= floor
    ]


def _label(crop: dict[str, Any]) -> str:
    width, height = box_size(crop["bbox_xyxy"])
    return (
        f"{crop['source_time_sec']:.1f}s {width}x{height}px "
        f"c{crop['detection_confidence']:.2f}"
    )


# --- run -----------------------------------------------------------------------


def _shot_rows(
    windows: list[Any], records: list[dict[str, Any]], config: PlayerProbeConfig
) -> list[dict[str, Any]]:
    rows = []
    for window in windows:
        frames = [r for r in records if r["shot_event_id"] == window.event_id]
        summary = summarize(frames, config.analysis)
        rows.append(
            {
                "event_id": window.event_id,
                "label": window.label,
                "start_sec": window.start_sec,
                "end_sec": window.end_sec,
                "frames": len(frames),
                "players_per_frame_p50": (
                    summary["players_per_frame"]["quantiles"] or {}
                ).get("p50"),
                "numbers_counted": summary["numbers"]["counted"],
                "frames_with_number": summary["numbers"]["frames_with_number"],
                "number_height_px": summary["numbers"]["height_px"],
                "numbers_inside_a_player_box": summary["numbers"][
                    "inside_a_player_box"
                ],
            }
        )
    return rows


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "---|" * len(headers),
        *("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows),
    ]


def _render_report(payload: dict[str, Any]) -> str:
    def fmt_q(q: dict[str, float] | None, digits: int = 0) -> str:
        if q is None:
            return "–"
        return " / ".join(
            f"{q[k]:.{digits}f}" for k in ("min", "p10", "p50", "p90", "max")
        )

    model, frames, latency = payload["model"], payload["frames"], payload["latency_ms"]
    analysis = payload["config"]["analysis"]
    lines = [
        "# Player and jersey-number probe (TASK 024)",
        "",
        f"> {DISCLAIMER}",
        "",
        f"- Model: `{model['model_key']}` rev {model['revision']}, device "
        f"{model['device']}, floor {model['min_detection_confidence']}, classes "
        f"{', '.join(model['classes'])}",
        f"- Counted boxes: confidence ≥ {analysis['count_confidence']}",
        f"- Frames: {frames['total']} ({frames[WHOLE_VIDEO]} at 1 fps, "
        f"{frames[SHOT_WINDOWS]} in {len(payload['shot_windows'])} shot windows"
        + (
            f", {frames[ALL_FRAMES]} in the whole video"
            if frames.get(ALL_FRAMES)
            else ""
        )
        + ")",
        f"- Latency per frame (ms): mean {latency['mean']:.1f}, "
        f"p50 {latency['p50']:.1f}, p95 {latency['p95']:.1f}; "
        f"wall {payload['wall_sec']:.0f} s",
        "",
        "Quantiles are min / p10 / p50 / p90 / max.",
        "",
    ]
    for name in (WHOLE_VIDEO, SHOT_WINDOWS):
        summary = payload["summary"][name]
        numbers = summary["numbers"]
        players_q = fmt_q(summary["players_per_frame"]["quantiles"])
        referees_q = fmt_q(summary["referees_per_frame"]["quantiles"])
        shares = ", ".join(
            f"{k} px {v:.0%}" if v is not None else f"{k} px –"
            for k, v in numbers["share_at_least_height_px"].items()
        )

        def share(value: float | None) -> str:
            return "" if value is None else f" ({value:.0%})"

        lines += [
            f"## {name} ({summary['frames']} frames)",
            "",
            f"- Players per frame (all `player*` classes): {players_q}",
            f"- Referees per frame: {referees_q}",
            f"- Number boxes: {numbers['counted']} in "
            f"{numbers['frames_with_number']} frames; height px "
            f"{fmt_q(numbers['height_px'])}; width px {fmt_q(numbers['width_px'])}",
            f"- Share of number boxes at least N px high: {shares}",
            f"- Number boxes inside a player box (IoS ≥ "
            f"{analysis['number_in_player_min_ios']}): "
            f"{numbers['inside_a_player_box']}"
            f"{share(numbers['inside_a_player_box_share'])}; player boxes with a "
            f"number: {numbers['players_with_a_number']}"
            f"{share(numbers['players_with_a_number_share'])}",
            "",
        ]
        lines += _table(
            [
                "Class",
                "Boxes ≥ floor",
                "Counted",
                "Frames",
                "Confidence bands",
                "Height px (counted)",
            ],
            [
                [
                    cls,
                    stats["detections_above_floor"],
                    stats["detections_counted"],
                    stats["frames_with_counted"],
                    ", ".join(
                        f"{k}: {v}" for k, v in stats["confidence_bands"].items()
                    ),
                    fmt_q(stats["height_px_counted"]),
                ]
                for cls, stats in summary["per_class"].items()
            ],
        )
        lines.append("")
    lines += ["## Shot windows", ""]
    lines += _table(
        [
            "Event",
            "Label",
            "Window (s)",
            "Frames",
            "Players p50",
            "Numbers",
            "Frames with number",
            "Number height px",
            "Inside a player",
        ],
        [
            [
                row["event_id"],
                row["label"],
                f"{row['start_sec']:.1f}–{row['end_sec']:.1f}",
                row["frames"],
                row["players_per_frame_p50"],
                row["numbers_counted"],
                row["frames_with_number"],
                fmt_q(row["number_height_px"]),
                row["numbers_inside_a_player_box"],
            ]
            for row in payload["shot_windows"]
        ],
    )
    lines += [
        "",
        "Contact sheets: `players.jpg` (player crops spread over box heights, 1 fps "
        "sample), `numbers.jpg` (number crops spread over box heights, all frames), "
        "`numbers_by_shot.jpg` (most confident number crops per shot window). Crops "
        "come from source pixels; labels give source time, box size and confidence.",
        "",
    ]
    return "\n".join(lines)


def run_player_probe(
    detector: DetectorAdapter,
    config_path: str | Path,
    source_path: str | Path,
    output_directory: str | Path,
    *,
    progress: Callable[[str], None] | None = None,
) -> Path:
    destination = Path(output_directory)
    if destination.exists():
        raise PlayerProbeError(
            f"Output already exists; refusing to overwrite: '{destination}'."
        )
    config = load_player_probe_config(config_path)
    source = Path(source_path)
    report = inspect_video(source)
    info = report["source_video"]
    width = int(report["probe"]["video_stream"]["width_px"])
    height = int(report["probe"]["video_stream"]["height_px"])
    roi = config.detection.content_roi
    if roi.x2 > width or roi.y2 > height:
        raise PlayerProbeError(f"content_roi exceeds the {width}x{height} frame.")
    gt_path = config.sampling.ground_truth
    try:
        truth = GroundTruthManifest.model_validate_json(gt_path.read_text("utf-8"))
    except (OSError, ValidationError) as exc:
        raise PlayerProbeError(
            f"Unable to load ground truth '{gt_path}': {exc}"
        ) from exc
    if truth.source_video.id != info["id"]:
        raise PlayerProbeError("The ground truth belongs to a different source video.")

    windows = shot_windows(
        truth,
        pre_release_sec=config.sampling.shot_window_pre_release_sec,
        post_anchor_sec=config.sampling.shot_window_post_anchor_sec,
        duration_sec=info["duration_sec"],
    )
    _, _, timeline = read_frame_timeline(source, ffprobe_executable="ffprobe")
    selected = select_probe_frames(
        timeline,
        duration_sec=info["duration_sec"],
        every_sec=config.sampling.whole_video_every_sec,
        windows=windows,
        all_frames=config.sampling.all_frames,
    )

    records: list[dict[str, Any]] = []
    latencies: list[float] = []
    by_index = {f.point.decode_index: f for f in selected}
    started = time.perf_counter()
    points = [f.point for f in selected]
    for count, (point, frame) in enumerate(
        iter_frames(source, points, width_px=width, height_px=height), start=1
    ):
        result = detector.predict(frame, roi=roi)
        latencies.append(result.latency_ms)
        probe_frame = by_index[point.decode_index]
        records.append(
            {
                "decode_index": point.decode_index,
                "source_time_sec": point.source_time_sec,
                "sets": probe_frame.sets,
                "shot_event_id": probe_frame.shot_event_id,
                "latency_ms": round(result.latency_ms, 2),
                "detections": [d.model_dump(mode="json") for d in result.detections],
            }
        )
        if progress is not None and count % 200 == 0:
            progress(f"{count}/{len(points)} frames")
    wall_sec = time.perf_counter() - started
    # iter_frames yields in decode order; keep the time order of the selection.
    records.sort(key=lambda r: r["source_time_sec"])

    floor = config.analysis.count_confidence
    sheets = config.contact_sheets
    whole = [r for r in records if WHOLE_VIDEO in r["sets"]]
    shots = [r for r in records if SHOT_WINDOWS in r["sets"]]
    player_crops = evenly_by_height(
        _candidates(whole, wanted=is_player, floor=floor), sheets.player_crops
    )
    number_crops = evenly_by_height(
        _candidates(records, wanted=lambda c: c == NUMBER_CLASS, floor=floor),
        sheets.number_crops,
    )
    shot_crops: list[dict[str, Any]] = []
    for window in windows:
        in_window = _candidates(
            [r for r in shots if r["shot_event_id"] == window.event_id],
            wanted=lambda c: c == NUMBER_CLASS,
            floor=floor,
        )
        in_window.sort(key=lambda c: (-c["detection_confidence"], c["key"]))
        shot_crops += in_window[: sheets.numbers_per_shot]

    wanted_indices = {
        c["decode_index"] for c in [*player_crops, *number_crops, *shot_crops]
    }
    tiles: dict[tuple[int, int], tuple[Image.Image, Image.Image]] = {}
    crop_points = [p for p in points if p.decode_index in wanted_indices]
    for point, frame in iter_frames(
        source, crop_points, width_px=width, height_px=height
    ):
        for crop in [*player_crops, *number_crops, *shot_crops]:
            if crop["decode_index"] == point.decode_index and crop["key"] not in tiles:
                tiles[crop["key"]] = (
                    crop_tile(frame, crop["bbox_xyxy"], sheets.player_tile_height_px),
                    crop_tile(frame, crop["bbox_xyxy"], sheets.number_tile_height_px),
                )

    ordered_latencies = sorted(latencies)
    metadata = detector.metadata
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "disclaimer": DISCLAIMER,
        "config_path": Path(config_path).as_posix(),
        "config": config.model_dump(mode="json"),
        "model": metadata.model_dump(mode="json"),
        "score_is_calibrated_probability": False,
        "inputs": {
            "source_video": {
                **info,
                "frame_width_px": width,
                "frame_height_px": height,
            },
            "ground_truth_path": gt_path.as_posix(),
            "ground_truth_sha256": sha256_file(gt_path),
        },
        "bbox_convention": "pixel xyxy, top-left origin, source frame size",
        "frames": {
            "total": len(records),
            WHOLE_VIDEO: len(whole),
            SHOT_WINDOWS: len(shots),
            ALL_FRAMES: sum(1 for r in records if ALL_FRAMES in r["sets"]),
        },
        "latency_ms": {
            "mean": statistics.fmean(ordered_latencies),
            "p50": quantiles(ordered_latencies)["p50"],
            "p95": ordered_latencies[
                min(
                    len(ordered_latencies) - 1,
                    round(0.95 * (len(ordered_latencies) - 1)),
                )
            ],
            "max": ordered_latencies[-1],
        },
        "wall_sec": wall_sec,
        "resources": {
            "peak_rss_bytes": _peak_rss_bytes(),
            "mps_driver_allocated_bytes": _mps_allocated_bytes(metadata.device),
        },
        "summary": {
            WHOLE_VIDEO: summarize(whole, config.analysis),
            SHOT_WINDOWS: summarize(shots, config.analysis),
        },
        "shot_windows": _shot_rows(windows, records, config),
        "contact_sheets": {
            "players.jpg": [
                {k: v for k, v in c.items() if k != "key"} for c in player_crops
            ],
            "numbers.jpg": [
                {k: v for k, v in c.items() if k != "key"} for c in number_crops
            ],
            "numbers_by_shot.jpg": [
                {k: v for k, v in c.items() if k != "key"} for c in shot_crops
            ],
        },
        "frame_records": records,
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    try:
        compose_sheet(
            [(tiles[c["key"]][0], _label(c)) for c in player_crops],
            tile_height_px=sheets.player_tile_height_px,
            title="Player crops (1 fps sample), spread over box heights",
        ).save(staging / "players.jpg", quality=90)
        compose_sheet(
            [(tiles[c["key"]][1], _label(c)) for c in number_crops],
            tile_height_px=sheets.number_tile_height_px,
            title="Number crops (all probe frames), spread over box heights",
        ).save(staging / "numbers.jpg", quality=90)
        compose_sheet(
            [
                (tiles[c["key"]][1], f"{c['shot_event_id']} {_label(c)}")
                for c in shot_crops
            ],
            tile_height_px=sheets.number_tile_height_px,
            title="Most confident number crops per shot window",
        ).save(staging / "numbers_by_shot.jpg", quality=90)
        (staging / "player_probe.json").write_text(
            json.dumps(payload, indent=1) + "\n", encoding="utf-8"
        )
        (staging / "report.md").write_text(_render_report(payload), encoding="utf-8")
        os.replace(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination / "player_probe.json"
