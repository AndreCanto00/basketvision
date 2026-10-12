"""Atomic persistence for segment-selection and ground-truth manifests."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from pydantic import ValidationError

from basketvision.annotation.schema import (
    GroundTruthAnnotation,
    GroundTruthManifest,
    Segment,
    SegmentManifest,
    SegmentReview,
    SelectionMode,
    SourceVideo,
)


class SegmentStorageError(RuntimeError):
    """Raised when a segment manifest cannot be loaded or stored safely."""


class GroundTruthStorageError(SegmentStorageError):
    """Raised when a ground-truth manifest cannot be loaded or stored safely."""


def source_from_video_report(report_path: str | Path) -> SourceVideo:
    path = Path(report_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        source = payload["source_video"]
        return SourceVideo(
            id=source["id"],
            path=source["path"],
            duration_sec=source["duration_sec"],
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValidationError) as exc:
        raise SegmentStorageError(
            f"Unable to load a valid video report from '{path}': {exc}"
        ) from exc


def load_manifest(
    path: str | Path,
    source_video: SourceVideo,
    *,
    default_selection_mode: SelectionMode = SelectionMode.STANDARD,
) -> SegmentManifest:
    manifest_path = Path(path)
    if not manifest_path.exists():
        return SegmentManifest(
            source_video=source_video,
            selection_mode=default_selection_mode,
        )
    try:
        manifest = SegmentManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except (OSError, ValidationError) as exc:
        raise SegmentStorageError(
            f"Unable to load a valid segment manifest from '{manifest_path}': {exc}"
        ) from exc
    if manifest.source_video.id != source_video.id:
        raise SegmentStorageError(
            "The segment manifest belongs to a different source video "
            f"('{manifest.source_video.id}' != '{source_video.id}')."
        )
    if abs(manifest.source_video.duration_sec - source_video.duration_sec) > 1e-6:
        raise SegmentStorageError(
            "The segment manifest source duration does not match the video report."
        )
    return manifest


def save_manifest_atomic(manifest: SegmentManifest, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    serialized = manifest.model_dump_json(indent=2) + "\n"
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(serialized)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, destination)
    except OSError as exc:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise SegmentStorageError(
            f"Unable to save segment manifest to '{destination}': {exc}"
        ) from exc
    return destination


def upsert_segment(manifest: SegmentManifest, segment: Segment) -> SegmentManifest:
    segments = [item for item in manifest.segments if item.id != segment.id]
    segments.append(segment)
    segments.sort(key=lambda item: (item.start_sec, item.end_sec, item.id))
    return SegmentManifest(
        schema_version=manifest.schema_version,
        selection_mode=manifest.selection_mode,
        source_video=manifest.source_video,
        segments=segments,
    )


def remove_segment(manifest: SegmentManifest, segment_id: str) -> SegmentManifest:
    return SegmentManifest(
        schema_version=manifest.schema_version,
        selection_mode=manifest.selection_mode,
        source_video=manifest.source_video,
        segments=[item for item in manifest.segments if item.id != segment_id],
    )


def _validate_ground_truth_selection(
    ground_truth: GroundTruthManifest,
    selection: SegmentManifest,
) -> None:
    if ground_truth.source_video.id != selection.source_video.id:
        raise GroundTruthStorageError(
            "The ground truth belongs to a different source video."
        )
    if (
        abs(
            ground_truth.source_video.duration_sec
            - selection.source_video.duration_sec
        )
        > 1e-6
    ):
        raise GroundTruthStorageError(
            "The ground-truth source duration does not match the selection."
        )
    if ground_truth.selection_mode is not selection.selection_mode:
        raise GroundTruthStorageError(
            "The ground-truth selection mode does not match segments.json."
        )
    expected = [segment.model_dump() for segment in selection.segments]
    actual = [segment.model_dump() for segment in ground_truth.segments]
    if actual != expected:
        raise GroundTruthStorageError(
            "The ground-truth segment snapshot does not match segments.json."
        )


def load_ground_truth(
    path: str | Path,
    selection: SegmentManifest,
) -> GroundTruthManifest:
    ground_truth_path = Path(path)
    if not ground_truth_path.exists():
        return GroundTruthManifest(
            selection_mode=selection.selection_mode,
            source_video=selection.source_video,
            segments=selection.segments,
        )
    try:
        ground_truth = GroundTruthManifest.model_validate_json(
            ground_truth_path.read_text(encoding="utf-8")
        )
    except (OSError, ValidationError) as exc:
        raise GroundTruthStorageError(
            f"Unable to load valid ground truth from '{ground_truth_path}': {exc}"
        ) from exc
    _validate_ground_truth_selection(ground_truth, selection)
    return ground_truth


def save_ground_truth_atomic(
    ground_truth: GroundTruthManifest,
    path: str | Path,
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    serialized = ground_truth.model_dump_json(indent=2) + "\n"
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(serialized)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, destination)
    except OSError as exc:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise GroundTruthStorageError(
            f"Unable to save ground truth to '{destination}': {exc}"
        ) from exc
    return destination


def import_ground_truth_atomic(
    payload: bytes | str,
    selection: SegmentManifest,
    path: str | Path,
) -> GroundTruthManifest:
    try:
        ground_truth = GroundTruthManifest.model_validate_json(payload)
    except ValidationError as exc:
        raise GroundTruthStorageError(
            f"Imported ground truth is invalid: {exc}"
        ) from exc
    _validate_ground_truth_selection(ground_truth, selection)
    save_ground_truth_atomic(ground_truth, path)
    return ground_truth


def upsert_annotation(
    ground_truth: GroundTruthManifest,
    annotation: GroundTruthAnnotation,
) -> GroundTruthManifest:
    annotations = [
        item
        for item in ground_truth.annotations
        if item.event_id != annotation.event_id
    ]
    annotations.append(annotation)
    annotations.sort(key=lambda item: (item.anchor_sec, item.event_id))
    return GroundTruthManifest(
        schema_version=ground_truth.schema_version,
        selection_mode=ground_truth.selection_mode,
        source_video=ground_truth.source_video,
        segments=ground_truth.segments,
        annotations=annotations,
        segment_reviews=ground_truth.segment_reviews,
    )


def remove_annotation(
    ground_truth: GroundTruthManifest,
    event_id: str,
) -> GroundTruthManifest:
    return GroundTruthManifest(
        schema_version=ground_truth.schema_version,
        selection_mode=ground_truth.selection_mode,
        source_video=ground_truth.source_video,
        segments=ground_truth.segments,
        annotations=[
            item for item in ground_truth.annotations if item.event_id != event_id
        ],
        segment_reviews=ground_truth.segment_reviews,
    )


def upsert_segment_review(
    ground_truth: GroundTruthManifest,
    review: SegmentReview,
) -> GroundTruthManifest:
    reviews = [
        item
        for item in ground_truth.segment_reviews
        if item.segment_id != review.segment_id
    ]
    reviews.append(review)
    reviews.sort(key=lambda item: item.segment_id)
    return GroundTruthManifest(
        schema_version=ground_truth.schema_version,
        selection_mode=ground_truth.selection_mode,
        source_video=ground_truth.source_video,
        segments=ground_truth.segments,
        annotations=ground_truth.annotations,
        segment_reviews=reviews,
    )
