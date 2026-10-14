"""Measure jersey-number reading against the reviewed number crops (TASK 028).

Reads every reviewed crop's number box from the source frame with the
EasyOCR recognizer (``players.numbers``), once per preprocessing variant.
When player tracks are given (TASK 026 ``player_tracks.json``), the crops of
the shot windows are also read by temporal vote: the number boxes of the
same track within a time window, taken from the probe detections. Writes
``number_reading.json``, ``report.md`` and ``errors.jpg`` (the wrong
readings at the operating confidence).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from basketvision.annotation.numbers import NumberCrop, is_number, load_number_crops
from basketvision.annotation.schema import SourceVideo
from basketvision.errors import BasketVisionError
from basketvision.players.numbers import (
    NumberReadingConfig,
    Reading,
    band_key,
    band_keys,
    crop_box,
    jersey_of,
    load_number_reading_config,
    make_reader,
    resolve,
    score,
    vote,
)
from basketvision.players.probe import SHOT_WINDOWS, intersection_over_smaller
from basketvision.utils.files import sha256_file
from basketvision.video.decode import iter_frames
from basketvision.video.metadata import inspect_video
from basketvision.video.sampling import read_frame_timeline

DISCLAIMER = (
    "Measured against human labels of a crop sample; rates on a few dozen "
    "crops are anecdotal. OCR confidences are the recognizer's scores, not "
    "calibrated probabilities."
)

Box = tuple[int, int, int, int]


class NumberReadingError(BasketVisionError):
    """Raised when the number reading measurement cannot run."""


def _track_jobs(
    crop: NumberCrop,
    tracks: list[dict[str, Any]],
    by_frame: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]],
    records: dict[int, dict[str, Any]],
    config: NumberReadingConfig,
) -> tuple[int | None, list[tuple[int, Box]]]:
    """The crop's track and the number boxes of that track near the crop."""
    temporal = config.temporal
    best, best_ios = None, temporal.min_player_ios
    for track, point in by_frame.get(crop.decode_index, []):
        ios = intersection_over_smaller(crop.box_xyxy, point["box"])
        if ios >= best_ios:
            best, best_ios = track, ios
    if best is None:
        return None, []
    jobs = []
    for point in best["points"]:
        if abs(point["source_time_sec"] - crop.source_time_sec) > temporal.window_sec:
            continue
        record = records.get(point["decode_index"])
        if record is None:
            continue
        inside = [
            d
            for d in record["detections"]
            if d["class_name"] == "number"
            and d["detection_confidence"] >= temporal.min_detection_confidence
            and intersection_over_smaller(d["bbox_xyxy"], point["box"])
            >= temporal.min_player_ios
        ]
        if inside:
            top = max(inside, key=lambda d: d["detection_confidence"])
            jobs.append((point["decode_index"], tuple(top["bbox_xyxy"])))
    return best["track_id"], jobs


def run_number_reading(
    config_path: str | Path,
    labels_path: str | Path,
    probe_path: str | Path,
    source_path: str | Path,
    out: str | Path,
    *,
    tracks_path: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> Path:
    started = time.perf_counter()
    destination = Path(out)
    if destination.exists():
        raise NumberReadingError(f"Refusing to overwrite '{destination}'.")
    say = progress or (lambda _: None)
    config = load_number_reading_config(config_path)
    source = Path(source_path)
    report = inspect_video(source)
    info = report["source_video"]
    labels_file = Path(labels_path)
    manifest = load_number_crops(
        labels_file,
        SourceVideo(
            id=info["id"], path=info["path"], duration_sec=info["duration_sec"]
        ),
    )
    crops = [c for c in manifest.crops if c.reviewed and c.label is not None]
    if not crops:
        raise NumberReadingError(f"No reviewed crop in '{labels_file}'.")
    probe_file = Path(probe_path)
    probe = json.loads(probe_file.read_text(encoding="utf-8"))
    if probe["inputs"]["source_video"]["id"] != info["id"]:
        raise NumberReadingError("The probe belongs to a different source video.")
    records = {r["decode_index"]: r for r in probe["frame_records"]}

    tracks: list[dict[str, Any]] = []
    tracks_file = None if tracks_path is None else Path(tracks_path)
    if tracks_file is not None:
        tracks = json.loads(tracks_file.read_text(encoding="utf-8"))["tracks"]
    by_frame: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for track in tracks:
        for point in track["points"]:
            by_frame[point["decode_index"]].append((track, point))

    jobs: set[tuple[int, Box]] = set()
    temporal_of: dict[str, tuple[int | None, list[tuple[int, Box]]]] = {}
    for crop in crops:
        jobs.add((crop.decode_index, tuple(crop.box_xyxy)))
        if tracks and crop.sample_set == SHOT_WINDOWS:
            track_id, track_jobs = _track_jobs(crop, tracks, by_frame, records, config)
            temporal_of[crop.crop_id] = (track_id, track_jobs)
            jobs.update(track_jobs)
    say(f"{len(crops)} reviewed crops, {len(jobs)} number boxes to read")

    reader = make_reader(config.recognizer)
    width = int(report["probe"]["video_stream"]["width_px"])
    height = int(report["probe"]["video_stream"]["height_px"])
    _, _, timeline = read_frame_timeline(source, ffprobe_executable="ffprobe")
    boxes_by_frame: dict[int, list[Box]] = defaultdict(list)
    for decode_index, box in jobs:
        boxes_by_frame[decode_index].append(box)
    points = [p for p in timeline if p.decode_index in boxes_by_frame]
    readings: dict[tuple[int, Box, str], Reading] = {}
    jerseys: dict[tuple[int, Box], str] = {}
    read_sec = 0.0
    for point, frame in iter_frames(source, points, width_px=width, height_px=height):
        for box in boxes_by_frame[point.decode_index]:
            crop_rgb = crop_box(frame, box, config.margin)
            jersey = jersey_of(frame, box, config.jersey)
            jerseys[(point.decode_index, box)] = jersey
            for variant in config.variants:
                key = (point.decode_index, box, variant)
                if crop_rgb is None:
                    readings[key] = Reading(None, 0.0, "")
                    continue
                tick = time.perf_counter()
                readings[key] = reader.read(crop_rgb, variant, jersey)
                read_sec += time.perf_counter() - tick
    say(f"{len(readings)} readings in {read_sec:.1f} s")

    # The closed set "labels_by_jersey" is an oracle player list: the numbers
    # labelled on crops of each jersey. It bounds what the real list (from
    # the first 30 s, TASK 027) can give.
    oracle: dict[str, set[str]] = defaultdict(set)
    for crop in crops:
        if is_number(crop.label):
            oracle[jerseys[(crop.decode_index, tuple(crop.box_xyxy))]].add(crop.label)

    def allowed(mode: str, jersey: str) -> set[str] | None:
        return None if mode == "open" else oracle.get(jersey, set())

    rows = []
    for crop in crops:
        key = (crop.decode_index, tuple(crop.box_xyxy))
        jersey = jerseys[key]
        row: dict[str, Any] = {
            "crop_id": crop.crop_id,
            "image": crop.image,
            "label": crop.label,
            "jersey": jersey,
            "source_time_sec": crop.source_time_sec,
            "sample_set": crop.sample_set,
            "box_height_px": crop.box_xyxy[3] - crop.box_xyxy[1],
            "detection_confidence": crop.detection_confidence,
            "readings": {
                v: _reading_json(readings[(*key, v)]) for v in config.variants
            },
            "temporal": None,
        }
        if crop.crop_id in temporal_of:
            track_id, track_jobs = temporal_of[crop.crop_id]
            row["temporal"] = {
                "track_id": track_id,
                "number_boxes": len(track_jobs),
                "voted": {
                    v: {
                        mode: vote(
                            [readings[(d, b, v)] for d, b in track_jobs],
                            config.temporal,
                            allowed(mode, jersey),
                        )
                        for mode in config.set_modes
                    }
                    for v in config.variants
                },
                "readings": {
                    v: dict(
                        Counter(readings[(d, b, v)].text or "-" for d, b in track_jobs)
                    )
                    for v in config.variants
                },
            }
        rows.append(row)

    metrics = {
        v: {
            mode: _metrics(rows, v, mode, config, lambda j, m=mode: allowed(m, j))
            for mode in config.set_modes
        }
        for v in config.variants
    }
    summary = [
        {
            "variant": v,
            "set_mode": mode,
            "single": metrics[v][mode]["operating"],
            "vote": metrics[v][mode]["temporal"]["vote"],
            "single_on_vote_crops": metrics[v][mode]["temporal"]["single"],
        }
        for v in config.variants
        for mode in config.set_modes
    ]
    best = max(
        summary,
        key=lambda s: (s["single"]["correct"] - 3 * s["single"]["wrong"]),
    )
    best_allowed = lambda j: allowed(best["set_mode"], j)  # noqa: E731
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    try:
        errors = [
            r
            for r in rows
            if (text := _single(r, best["variant"], config, best_allowed)) is not None
            and text != r["label"]
        ]
        _error_sheet(
            staging / "errors.jpg",
            labels_file.parent,
            errors,
            lambda r: _single(r, best["variant"], config, best_allowed),
        )
        payload = {
            "schema_version": "1.1",
            "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "disclaimer": DISCLAIMER,
            "config_path": Path(config_path).as_posix(),
            "config": config.model_dump(mode="json"),
            "inputs": {
                "source_video": info,
                "labels_path": labels_file.as_posix(),
                "labels_sha256": sha256_file(labels_file),
                "labels_review_complete": manifest.is_complete,
                "probe_path": probe_file.as_posix(),
                "probe_sha256": sha256_file(probe_file),
                "tracks_path": None if tracks_file is None else tracks_file.as_posix(),
                "tracks_sha256": None
                if tracks_file is None
                else sha256_file(tracks_file),
            },
            "labels": dict(Counter(c.label for c in crops)),
            "jerseys": {
                j: dict(Counter(r["label"] for r in rows if r["jersey"] == j))
                for j in sorted({r["jersey"] for r in rows})
            },
            "oracle_numbers_by_jersey": {j: sorted(n) for j, n in oracle.items()},
            "number_boxes_read": len(jobs),
            "read_sec": round(read_sec, 2),
            "ms_per_reading": round(1000 * read_sec / len(readings), 2)
            if readings
            else None,
            "summary": summary,
            "best": {"variant": best["variant"], "set_mode": best["set_mode"]},
            "metrics": metrics,
            "crops": rows,
            "errors_sheet": [r["crop_id"] for r in errors],
            "wall_sec": round(time.perf_counter() - started, 2),
        }
        (staging / "number_reading.json").write_text(
            json.dumps(payload, indent=1) + "\n", encoding="utf-8"
        )
        (staging / "report.md").write_text(_render_report(payload), encoding="utf-8")
        os.replace(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination / "number_reading.json"


def _reading_json(reading: Reading) -> dict[str, Any]:
    return {
        "text": reading.text,
        "confidence": round(reading.confidence, 4),
        "raw": reading.raw,
    }


def _single(
    row: dict[str, Any],
    variant: str,
    config: NumberReadingConfig,
    allowed: Callable[[str], set[str] | None],
    *,
    ocr_threshold: float | None = None,
    detector_filter: bool = True,
) -> str | None:
    """A crop's single reading after the operating filters and the set."""
    reading = row["readings"][variant]
    threshold = config.operating_confidence if ocr_threshold is None else ocr_threshold
    if reading["text"] is None or reading["confidence"] < threshold:
        return None
    if (
        detector_filter
        and row["detection_confidence"] < config.operating_detection_confidence
    ):
        return None
    return resolve([reading["text"]], allowed(row["jersey"]), 1, 0.0)


def _metrics(
    rows: list[dict[str, Any]],
    variant: str,
    mode: str,
    config: NumberReadingConfig,
    allowed: Callable[[str], set[str] | None],
) -> dict[str, Any]:
    def pairs(
        subset: list[dict[str, Any]], **kwargs: Any
    ) -> list[tuple[str, str | None]]:
        return [
            (r["label"], _single(r, variant, config, allowed, **kwargs)) for r in subset
        ]

    def grouped(
        key: Callable[[dict[str, Any]], str],
        order: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            groups[key(row)].append(row)
        keys = [k for k in order if k in groups] if order else sorted(groups)
        return {k: score(pairs(groups[k], **kwargs)) for k in keys}

    confusions = Counter(
        (r["label"], text)
        for r in rows
        if (text := _single(r, variant, config, allowed)) is not None
        and text != r["label"]
    )
    voted_rows = [r for r in rows if r["temporal"] is not None]
    with_track = [r for r in voted_rows if r["temporal"]["track_id"] is not None]
    return {
        "sweep_without_detector_filter": [
            {
                "threshold": t,
                **score(pairs(rows, ocr_threshold=t, detector_filter=False)),
            }
            for t in config.confidence_sweep
        ],
        "operating": score(pairs(rows)),
        "operating_without_detector_filter": score(pairs(rows, detector_filter=False)),
        "by_jersey": grouped(lambda r: r["jersey"]),
        "by_box_height_px": grouped(
            lambda r: band_key(r["box_height_px"], config.height_bands_px),
            band_keys(config.height_bands_px),
        ),
        "by_detection_confidence_without_detector_filter": grouped(
            lambda r: band_key(
                r["detection_confidence"], config.detection_confidence_bands
            ),
            band_keys(config.detection_confidence_bands),
            detector_filter=False,
        ),
        "by_sample_set": grouped(lambda r: r["sample_set"]),
        "confusions": [
            {"label": label, "read": text, "count": count}
            for (label, text), count in confusions.most_common()
        ],
        "temporal": {
            "window_crops": len(voted_rows),
            "with_track": len(with_track),
            "single": score(pairs(with_track)),
            "vote": score(
                [
                    (r["label"], r["temporal"]["voted"][variant][mode])
                    for r in with_track
                ]
            ),
        },
    }


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except OSError:
        return ImageFont.load_default()


def _error_sheet(
    path: Path,
    crops_root: Path,
    errors: list[dict[str, Any]],
    read_of: Callable[[dict[str, Any]], str | None],
) -> None:
    cell_w, cell_h, columns = 160, 200, 8
    rows = max(1, (len(errors) + columns - 1) // columns)
    sheet = Image.new("RGB", (cell_w * columns, cell_h * rows), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    font = _font(14)
    if not errors:
        draw.text((8, 8), "No wrong reading.", fill=(0, 0, 0), font=font)
    for index, row in enumerate(errors):
        x, y = (index % columns) * cell_w, (index // columns) * cell_h
        with Image.open(crops_root / row["image"]) as image:
            thumb = image.convert("RGB")
            thumb.thumbnail((cell_w - 8, cell_h - 40))
            sheet.paste(thumb, (x + 4, y + 4))
        read = read_of(row)
        draw.text(
            (x + 4, y + cell_h - 34),
            f"{row['crop_id']} label {row['label']}",
            fill=(0, 0, 0),
            font=font,
        )
        draw.text((x + 4, y + cell_h - 18), f"read {read}", fill=(200, 0, 0), font=font)
    sheet.save(path, quality=90)


def _fmt(value: float | None) -> str:
    return "–" if value is None else f"{value:.2f}"


def _score_row(name: str, s: dict[str, Any]) -> str:
    return (
        f"| {name} | {s['legible']} | {s['correct']} | {s['wrong']} | "
        f"{s['abstained']} | {_fmt(s['precision'])} | {_fmt(s['coverage'])} | "
        f"{_fmt(s['accuracy'])} | {s['false_readings_on_not_legible']} / "
        f"{s['not_legible']} |"
    )


HEADER = (
    "| | Legible | Correct | Wrong | Abstained | Precision | Coverage | "
    "Accuracy | False readings / not legible |\n|---|---|---|---|---|---|---|---|---|"
)


def _render_report(payload: dict[str, Any]) -> str:
    config = payload["config"]
    best = payload["best"]
    lines = [
        "# Jersey-number reading (TASK 028)",
        "",
        payload["disclaimer"],
        "",
        f"- Labels: `{payload['inputs']['labels_path']}` "
        f"(review complete: {payload['inputs']['labels_review_complete']}) — "
        + ", ".join(f"{k}: {v}" for k, v in sorted(payload["labels"].items())),
        "- Jersey by brightness (≤ "
        f"{config['jersey']['dark_max_brightness']:g} = dark): "
        + "; ".join(
            f"{j}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items()))
            for j, c in payload["jerseys"].items()
        ),
        "- Oracle numbers by jersey (closed set `labels_by_jersey`, an upper "
        "bound for a player list): "
        + "; ".join(
            f"{j}: {', '.join(n)}"
            for j, n in sorted(payload["oracle_numbers_by_jersey"].items())
        ),
        (
            f"- Recognizer: EasyOCR {config['recognizer']['package_version']} "
            f"`{config['recognizer']['model']}`, digits only, margin {config['margin']}"
            if config["recognizer"]["package"] == "easyocr"
            else f"- Recognizer: `{config['recognizer']['model_id']}` (SmolVLM LoRA, "
            f"inference-models {config['recognizer']['package_version']}), prompt "
            f'"{config["recognizer"]["prompt"]}", margin {config["margin"]}'
        ),
        f"- Number boxes read: {payload['number_boxes_read']} "
        f"({payload['read_sec']} s of OCR, {payload['ms_per_reading']} ms per "
        "reading)",
        f"- Operating point: OCR confidence ≥ {config['operating_confidence']}, "
        f"detector confidence ≥ {config['operating_detection_confidence']} "
        "(weaker boxes abstain)",
        f"- Best (correct − 3 × wrong, single): `{best['variant']}` / "
        f"`{best['set_mode']}`",
        "",
        "Precision = correct / read; coverage = read / legible; accuracy = "
        "correct / legible.",
        "",
        "## Summary (operating point)",
        "",
        "| Variant / set | Single: correct | wrong | abstained | precision | "
        "false readings | Vote crops: single correct / wrong | vote correct / "
        "wrong | vote false readings |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in payload["summary"]:
        single, vote_, base = row["single"], row["vote"], row["single_on_vote_crops"]
        lines.append(
            f"| `{row['variant']}` / `{row['set_mode']}` | {single['correct']} | "
            f"{single['wrong']} | {single['abstained']} | "
            f"{_fmt(single['precision'])} | "
            f"{single['false_readings_on_not_legible']} / {single['not_legible']} | "
            f"{base['correct']} / {base['wrong']} | "
            f"{vote_['correct']} / {vote_['wrong']} | "
            f"{vote_['false_readings_on_not_legible']} / {vote_['not_legible']} |"
        )
    for variant, modes in payload["metrics"].items():
        for mode, metrics in modes.items():
            lines += ["", f"## `{variant}` / `{mode}`", "", HEADER]
            lines.append(_score_row("operating", metrics["operating"]))
            lines.append(
                _score_row(
                    "without detector filter",
                    metrics["operating_without_detector_filter"],
                )
            )
            for title, key in (
                ("Jersey", "by_jersey"),
                ("Number box height (px)", "by_box_height_px"),
                (
                    "Detector confidence (without detector filter)",
                    "by_detection_confidence_without_detector_filter",
                ),
                ("Sample set", "by_sample_set"),
            ):
                lines += ["", f"### {title}", "", HEADER]
                lines += [_score_row(k, s) for k, s in metrics[key].items()]
            temporal = metrics["temporal"]
            lines += [
                "",
                f"### Temporal vote ({temporal['with_track']} of "
                f"{temporal['window_crops']} window crops on a track)",
                "",
                HEADER,
                _score_row("single box", temporal["single"]),
                _score_row("vote", temporal["vote"]),
                "",
                "### Wrong readings (operating point)",
                "",
            ]
            lines += [
                f"- {c['label']} read as {c['read']}: {c['count']}"
                for c in metrics["confusions"]
            ] or ["- none"]
    sweep = payload["metrics"][best["variant"]]["open"]["sweep_without_detector_filter"]
    lines += [
        "",
        f"## OCR confidence sweep (`{best['variant']}`, open set, no detector filter)",
        "",
        HEADER,
    ]
    lines += [_score_row(f"≥ {s['threshold']}", s) for s in sweep]
    lines.append("")
    return "\n".join(lines)
