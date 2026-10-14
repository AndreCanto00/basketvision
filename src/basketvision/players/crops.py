"""Sample player crops for team labelling (TASK 025) and number crops (TASK 028).

Crops come from the TASK 024 probe detections (no new model run): an equal
share from the 1 fps whole-video sample and from the shot windows, spread
evenly over time, at most one crop per box. Each crop is saved from source
pixels with a margin, and the labels file (``team_crop_labels.json`` or
``number_crop_labels.json``) is created with empty labels.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image

from basketvision.annotation.identity_labels import (
    IdentityCrop,
    IdentityCropManifest,
)
from basketvision.annotation.numbers import NumberCrop, NumberCropManifest
from basketvision.annotation.schema import SourceVideo
from basketvision.annotation.teams import (
    CropSampling,
    TeamCrop,
    TeamCropManifest,
    TeamLabelStorageError,
    save_atomic,
)
from basketvision.players.probe import ALL_FRAMES, SHOT_WINDOWS, WHOLE_VIDEO
from basketvision.utils.files import sha256_file
from basketvision.video.decode import iter_frames
from basketvision.video.metadata import inspect_video
from basketvision.video.sampling import read_frame_timeline

SAMPLING_METHOD = (
    "equal share per probe set; boxes of the listed classes at or above "
    "min_confidence, ordered by (time, box index), taken at evenly spaced ranks"
)


def evenly_spaced(items: list[Any], count: int) -> list[Any]:
    if count <= 0 or not items:
        return []
    if len(items) <= count:
        return list(items)
    step = len(items) / count
    return [items[int(i * step)] for i in range(count)]


def sample_boxes(
    frame_records: list[dict[str, Any]],
    *,
    count: int,
    classes: list[str],
    min_confidence: float,
) -> list[dict[str, Any]]:
    """``count`` boxes, half per probe set, spread evenly over time."""
    by_set: dict[str, list[dict[str, Any]]] = {WHOLE_VIDEO: [], SHOT_WINDOWS: []}
    for record in sorted(frame_records, key=lambda r: r["source_time_sec"]):
        # A frame in both sets counts for the whole-video sample only.
        sample_set = WHOLE_VIDEO if WHOLE_VIDEO in record["sets"] else SHOT_WINDOWS
        for index, detection in enumerate(record["detections"]):
            if (
                detection["class_name"] in classes
                and detection["detection_confidence"] >= min_confidence
            ):
                by_set[sample_set].append(
                    {
                        "sample_set": sample_set,
                        "decode_index": record["decode_index"],
                        "source_time_sec": record["source_time_sec"],
                        "box_index": index,
                        "detection": detection,
                    }
                )
    first = count // 2
    chosen = evenly_spaced(by_set[WHOLE_VIDEO], first)
    chosen += evenly_spaced(by_set[SHOT_WINDOWS], count - len(chosen))
    return sorted(chosen, key=lambda c: (c["source_time_sec"], c["box_index"]))


def sample_span_boxes(
    frame_records: list[dict[str, Any]],
    *,
    count: int,
    classes: list[str],
    min_confidence: float,
    start_sec: float,
    end_sec: float,
) -> list[dict[str, Any]]:
    """``count`` boxes of the all-frames set inside [start_sec, end_sec),
    spread evenly over (time, box index)."""
    pool = [
        {
            "sample_set": ALL_FRAMES,
            "decode_index": record["decode_index"],
            "source_time_sec": record["source_time_sec"],
            "box_index": index,
            "detection": detection,
        }
        for record in sorted(frame_records, key=lambda r: r["source_time_sec"])
        if ALL_FRAMES in record["sets"]
        and start_sec <= record["source_time_sec"] < end_sec
        for index, detection in enumerate(record["detections"])
        if detection["class_name"] in classes
        and detection["detection_confidence"] >= min_confidence
    ]
    return evenly_spaced(pool, count)


def _crop(frame: Any, box: list[int], margin: float) -> Image.Image:
    x1, y1, x2, y2 = box
    mx, my = round((x2 - x1) * margin), round((y2 - y1) * margin)
    height, width = frame.shape[:2]
    return Image.fromarray(
        frame[
            max(0, y1 - my) : min(height, y2 + my),
            max(0, x1 - mx) : min(width, x2 + mx),
        ]
    )


def write_team_crops(
    probe_path: str | Path,
    source_path: str | Path,
    labels_path: str | Path,
    *,
    count: int = 300,
    classes: list[str] | None = None,
    min_confidence: float = 0.3,
    margin: float = 0.05,
) -> Path:
    """Create ``labels_path`` and its ``<stem>/`` crop directory (never overwrites)."""
    return _write_crops(
        probe_path,
        source_path,
        labels_path,
        count=count,
        classes=classes,
        min_confidence=min_confidence,
        margin=margin,
        prefix="crop",
        crop_model=TeamCrop,
        manifest_model=TeamCropManifest,
    )


def write_number_crops(
    probe_path: str | Path,
    source_path: str | Path,
    labels_path: str | Path,
    *,
    count: int = 200,
    min_confidence: float = 0.3,
    margin: float = 0.3,
) -> Path:
    """Crops of the ``number`` boxes; a wide margin shows the jersey around them."""
    return _write_crops(
        probe_path,
        source_path,
        labels_path,
        count=count,
        classes=["number"],
        min_confidence=min_confidence,
        margin=margin,
        prefix="num",
        crop_model=NumberCrop,
        manifest_model=NumberCropManifest,
    )


def write_identity_crops(
    probe_path: str | Path,
    source_path: str | Path,
    labels_path: str | Path,
    *,
    span_sec: tuple[float, float],
    count: int = 300,
    min_confidence: float = 0.5,
    margin: float = 0.1,
) -> Path:
    """Player and referee crops of the test span (all-frames probe), for
    team + number labels (TASK 027)."""
    return _write_crops(
        probe_path,
        source_path,
        labels_path,
        count=count,
        classes=None,
        min_confidence=min_confidence,
        margin=margin,
        prefix="idc",
        crop_model=IdentityCrop,
        manifest_model=IdentityCropManifest,
        span_sec=span_sec,
        method=(
            f"all-frames boxes of the listed classes at or above min_confidence "
            f"in [{span_sec[0]:g}, {span_sec[1]:g}) s, ordered by (time, box "
            "index), taken at evenly spaced ranks"
        ),
    )


def _write_crops(
    probe_path: str | Path,
    source_path: str | Path,
    labels_path: str | Path,
    *,
    count: int,
    classes: list[str] | None,
    min_confidence: float,
    margin: float,
    prefix: str,
    crop_model: type[TeamCrop],
    manifest_model: type[TeamCropManifest],
    span_sec: tuple[float, float] | None = None,
    method: str = SAMPLING_METHOD,
) -> Path:
    labels_file = Path(labels_path)
    crops_dir = labels_file.parent / labels_file.stem
    for path in (labels_file, crops_dir):
        if path.exists():
            raise TeamLabelStorageError(f"Refusing to overwrite '{path}'.")
    probe_file = Path(probe_path)
    probe = json.loads(probe_file.read_text(encoding="utf-8"))
    source = Path(source_path)
    report = inspect_video(source)
    info = report["source_video"]
    if probe["inputs"]["source_video"]["id"] != info["id"]:
        raise TeamLabelStorageError("The probe belongs to a different source video.")
    classes = classes or [
        c for c in probe["model"]["classes"] if c.startswith("player") or c == "referee"
    ]
    chosen = (
        sample_boxes(
            probe["frame_records"],
            count=count,
            classes=classes,
            min_confidence=min_confidence,
        )
        if span_sec is None
        else sample_span_boxes(
            probe["frame_records"],
            count=count,
            classes=classes,
            min_confidence=min_confidence,
            start_sec=span_sec[0],
            end_sec=span_sec[1],
        )
    )
    width = int(report["probe"]["video_stream"]["width_px"])
    height = int(report["probe"]["video_stream"]["height_px"])
    _, _, timeline = read_frame_timeline(source, ffprobe_executable="ffprobe")
    wanted = {c["decode_index"] for c in chosen}
    points = [p for p in timeline if p.decode_index in wanted]

    labels_file.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{crops_dir.name}-", dir=crops_dir.parent))
    crops: list[TeamCrop] = []
    try:
        names: dict[tuple[int, int], str] = {
            (c["decode_index"], c["box_index"]): f"{prefix}_{i:04d}"
            for i, c in enumerate(chosen, start=1)
        }
        for point, frame in iter_frames(
            source, points, width_px=width, height_px=height
        ):
            for item in chosen:
                if item["decode_index"] == point.decode_index:
                    crop_id = names[(item["decode_index"], item["box_index"])]
                    _crop(frame, item["detection"]["bbox_xyxy"], margin).save(
                        staging / f"{crop_id}.jpg", quality=95
                    )
        for item in chosen:
            detection = item["detection"]
            crop_id = names[(item["decode_index"], item["box_index"])]
            crops.append(
                crop_model(
                    crop_id=crop_id,
                    image=f"{crops_dir.name}/{crop_id}.jpg",
                    decode_index=item["decode_index"],
                    source_time_sec=item["source_time_sec"],
                    sample_set=item["sample_set"],
                    box_xyxy=tuple(detection["bbox_xyxy"]),
                    detector_class=detection["class_name"],
                    detection_confidence=detection["detection_confidence"],
                )
            )
        manifest = manifest_model(
            source_video=SourceVideo(
                id=info["id"], path=info["path"], duration_sec=info["duration_sec"]
            ),
            sampling=CropSampling(
                probe_path=probe_file.as_posix(),
                probe_sha256=sha256_file(probe_file),
                method=method,
                classes=classes,
                min_confidence=min_confidence,
                per_set={
                    s: sum(1 for c in crops if c.sample_set == s)
                    for s in sorted({c.sample_set for c in crops})
                },
                margin=margin,
            ),
            crops=crops,
        )
        os.replace(staging, crops_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return save_atomic(manifest, labels_file)
