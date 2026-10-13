"""Propagate manually initialized hoop boxes between keyframes (TASK 011).

Each visible keyframe of the hoop ROI manifest is an *anchor*. From every anchor
the hoop is followed frame by frame forwards and backwards with normalized
cross-correlation (NCC) template matching on a downscaled grayscale picture,
until the next anchor, a ``not_visible`` interval or the segment boundary.

A frame only receives a box when the match is reliable:

* the running template matches with ``score >= min_score``;
* the original keyframe template still matches at that position with
  ``anchor_score >= min_anchor_score`` (drift guard: the running template is
  slowly updated and could otherwise wander off the rim);
* the step from the previous position is at most ``max_step_px``.

Otherwise the frame is ``unknown`` with an explicit reason and no box. After
``max_failed_frames`` consecutive failures the pass is *lost*; with
``reacquire`` it searches the whole picture for the keyframe template and
resumes only above ``reacquire_min_score``. Where the forward and backward
passes both give a box and they disagree by more than ``conflict_px`` the frame
is ``unknown`` (``conflict``) rather than guessing which one is right.

The box keeps the keyframe size (no scale estimation): zoom changes surface as
low scores, i.e. ``unknown``, not as wrong boxes.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import yaml
from pydantic import Field, ValidationError

from basketvision.annotation.hoop import HoopRoiManifest, HoopSide, HoopStatus
from basketvision.annotation.schema import StrictModel
from basketvision.config import ConfigError, StrictConfig
from basketvision.models.base import Roi

DEFAULT_HOOP_TRACKING_CONFIG = Path("configs/hoop_tracking.yaml")


class HoopTrackingConfig(StrictConfig):
    schema_version: Literal["1.0"]
    # Game picture inside the screen recording; the search never leaves it.
    content_roi: Roi
    downscale: int = Field(ge=1, le=8)
    context_margin_px: int = Field(ge=0)
    search_radius_px: int = Field(gt=0)
    max_step_px: int = Field(gt=0)
    min_score: float = Field(gt=0, lt=1)
    min_anchor_score: float = Field(gt=0, lt=1)
    template_update_min_score: float = Field(gt=0, le=1)
    template_update_rate: float = Field(ge=0, le=1)
    max_failed_frames: int = Field(ge=1)
    reacquire: bool
    reacquire_min_score: float = Field(gt=0, lt=1)
    conflict_px: float = Field(gt=0)
    overlay_video_width_px: int = Field(gt=0)


def load_hoop_tracking_config(path: str | Path) -> HoopTrackingConfig:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return HoopTrackingConfig.model_validate(payload)
    except OSError as exc:
        raise ConfigError(f"Unable to read '{config_path}': {exc}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(
            f"Invalid hoop tracking config '{config_path}': {exc}"
        ) from exc


class TrackStatus(StrEnum):
    ANNOTATED = "annotated"  # the keyframe itself: the human box
    PROPAGATED = "propagated"
    NOT_VISIBLE = "not_visible"  # inside a manual not-visible interval
    UNKNOWN = "unknown"


class UnknownReason(StrEnum):
    NO_ANCHOR = "no_anchor"  # no keyframe pass reaches this frame
    LOW_SCORE = "low_score"
    DRIFT = "drift"  # the keyframe template no longer matches there
    IMPLAUSIBLE_JUMP = "implausible_jump"
    OUT_OF_VIEW = "out_of_view"  # the search window left the picture
    LOST = "lost"  # too many consecutive failures, not reacquired
    CONFLICT = "conflict"  # forward and backward passes disagree


class HoopTrackFrame(StrictModel):
    decode_index: int = Field(ge=0)
    source_time_sec: float = Field(ge=0)
    status: TrackStatus
    side: HoopSide | None = None
    box: Roi | None = None
    # NCC of the running template, and of the keyframe template at that spot.
    score: float | None = None
    anchor_score: float | None = None
    anchor_id: str | None = None  # keyframe entry the box was propagated from
    reacquired: bool = False
    reason: UnknownReason | None = None
    # Manual interval containing this time, and how far (px, box centres) the
    # tracked box is from that interval's constant box.
    manual_entry_id: str | None = None
    offset_from_manual_px: float | None = None


@dataclass(frozen=True)
class FrameRef:
    decode_index: int
    source_time_sec: float


@dataclass(frozen=True)
class _Anchor:
    entry_id: str
    frame_index: int
    side: HoopSide
    box: Roi


@dataclass(frozen=True)
class _Candidate:
    anchor: _Anchor
    box: tuple[float, float, float, float] | None
    score: float | None
    anchor_score: float | None
    reacquired: bool
    reason: UnknownReason | None

    @property
    def accepted(self) -> bool:
        return self.reason is None


def prepare_frame(rgb: np.ndarray, config: HoopTrackingConfig) -> np.ndarray:
    """Grayscale content picture, downscaled: the tracker's working image."""
    roi = config.content_roi
    crop = rgb[roi.y1 : roi.y2, roi.x1 : roi.x2]
    gray = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_RGB2GRAY)
    if config.downscale == 1:
        return gray
    size = (gray.shape[1] // config.downscale, gray.shape[0] // config.downscale)
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


def _match(image: np.ndarray, template: np.ndarray) -> np.ndarray:
    result = cv2.matchTemplate(
        image.astype(np.float32, copy=False), template, cv2.TM_CCOEFF_NORMED
    )
    # Flat (zero-variance) windows are undefined for NCC: treat as no match.
    return np.nan_to_num(result, nan=-1.0, posinf=-1.0, neginf=-1.0)


def _centre(box: tuple[float, float, float, float] | Roi) -> tuple[float, float]:
    if isinstance(box, Roi):
        box = (box.x1, box.y1, box.x2, box.y2)
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _template_rect(
    box: Roi, config: HoopTrackingConfig, image_shape: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Keyframe box plus context margin, in working pixels, inside the image."""
    roi, ds, m = config.content_roi, config.downscale, config.context_margin_px
    height, width = image_shape
    x1 = max(0, math.floor((box.x1 - m - roi.x1) / ds))
    y1 = max(0, math.floor((box.y1 - m - roi.y1) / ds))
    x2 = min(width, math.ceil((box.x2 + m - roi.x1) / ds))
    y2 = min(height, math.ceil((box.y2 + m - roi.y1) / ds))
    return x1, y1, x2, y2


def _run_pass(
    frames: Sequence[np.ndarray],
    anchor: _Anchor,
    indices: Sequence[int],
    config: HoopTrackingConfig,
) -> dict[int, _Candidate]:
    """Follow one anchor over ``indices`` (already ordered away from it)."""
    ds = config.downscale
    keyframe = frames[anchor.frame_index]
    tx1, ty1, tx2, ty2 = _template_rect(anchor.box, config, keyframe.shape)
    th, tw = ty2 - ty1, tx2 - tx1
    out: dict[int, _Candidate] = {}
    if th < 2 or tw < 2:
        for index in indices:
            out[index] = _Candidate(
                anchor, None, None, None, False, UnknownReason.OUT_OF_VIEW
            )
        return out
    anchor_tpl = keyframe[ty1:ty2, tx1:tx2].astype(np.float32)
    running = anchor_tpl.copy()
    radius = max(1, round(config.search_radius_px / ds))
    max_step = config.max_step_px / ds
    # Displacement of the template origin from the keyframe, in working px.
    dx = dy = vx = vy = 0.0
    failures = 0

    def box_at(ox: float, oy: float) -> tuple[float, float, float, float]:
        b = anchor.box
        return (b.x1 + ox * ds, b.y1 + oy * ds, b.x2 + ox * ds, b.y2 + oy * ds)

    def anchor_score_at(image: np.ndarray, x: int, y: int) -> float:
        patch = image[y : y + th, x : x + tw]
        return float(_match(patch, anchor_tpl)[0, 0])

    for index in indices:
        image = frames[index]
        height, width = image.shape
        if failures >= config.max_failed_frames:
            reason = UnknownReason.LOST
            if config.reacquire and height >= th and width >= tw:
                result = _match(image, anchor_tpl)
                y, x = np.unravel_index(int(np.argmax(result)), result.shape)
                best = float(result[y, x])
                if best >= config.reacquire_min_score:
                    dx, dy, vx, vy = float(x - tx1), float(y - ty1), 0.0, 0.0
                    running = anchor_tpl.copy()
                    failures = 0
                    out[index] = _Candidate(
                        anchor, box_at(dx, dy), best, best, True, None
                    )
                    continue
            out[index] = _Candidate(anchor, None, None, None, False, reason)
            continue

        px, py = dx + vx, dy + vy  # constant-velocity prediction
        ox, oy = tx1 + px, ty1 + py
        wx1 = max(0, math.floor(ox - radius))
        wy1 = max(0, math.floor(oy - radius))
        wx2 = min(width, math.ceil(ox + tw + radius))
        wy2 = min(height, math.ceil(oy + th + radius))
        reason: UnknownReason | None
        score = anchor_score = None
        if wx2 - wx1 < tw or wy2 - wy1 < th:
            reason = UnknownReason.OUT_OF_VIEW
        else:
            result = _match(image[wy1:wy2, wx1:wx2], running)
            ry, rx = np.unravel_index(int(np.argmax(result)), result.shape)
            x, y = wx1 + int(rx), wy1 + int(ry)
            score = float(result[ry, rx])
            anchor_score = anchor_score_at(image, x, y)
            nx, ny = float(x - tx1), float(y - ty1)
            if math.hypot(nx - dx, ny - dy) > max_step:
                reason = UnknownReason.IMPLAUSIBLE_JUMP
            elif score < config.min_score:
                reason = UnknownReason.LOW_SCORE
            elif anchor_score < config.min_anchor_score:
                reason = UnknownReason.DRIFT
            else:
                reason = None
                vx, vy, dx, dy = nx - dx, ny - dy, nx, ny
                failures = 0
                if score >= config.template_update_min_score:
                    rate = config.template_update_rate
                    patch = image[y : y + th, x : x + tw].astype(np.float32)
                    running = (1 - rate) * running + rate * patch
                out[index] = _Candidate(
                    anchor, box_at(dx, dy), score, anchor_score, False, None
                )
                continue
        # Failure: no box. Coast the search centre along the last velocity.
        failures += 1
        dx, dy = px, py
        out[index] = _Candidate(anchor, None, score, anchor_score, False, reason)
    return out


def _rounded_roi(box: tuple[float, float, float, float]) -> Roi:
    x1, y1, x2, y2 = (round(v) for v in box)
    return Roi(x1=max(0, x1), y1=max(0, y1), x2=x2, y2=y2)


def _resolve(
    candidates: list[_Candidate], config: HoopTrackingConfig
) -> tuple[_Candidate | None, UnknownReason | None]:
    """Pick the frame's box from the forward/backward candidates, or a reason."""
    accepted = [c for c in candidates if c.accepted]
    if not accepted:
        if not candidates:
            return None, UnknownReason.NO_ANCHOR
        return None, candidates[0].reason
    if len(accepted) == 2:
        a, b = accepted
        assert a.box is not None and b.box is not None
        if (
            a.anchor.side is not b.anchor.side
            or _distance(_centre(a.box), _centre(b.box)) > config.conflict_px
        ):
            return None, UnknownReason.CONFLICT
    best = max(accepted, key=lambda c: c.score or 0.0)
    return best, None


def track_hoop(
    frame_refs: Sequence[FrameRef],
    frames: Sequence[np.ndarray],
    manifest: HoopRoiManifest,
    config: HoopTrackingConfig,
    *,
    exclude_ids: frozenset[str] = frozenset(),
    progress: Callable[[str], None] | None = None,
) -> list[HoopTrackFrame]:
    """Per-frame hoop state for one ordered run of frames (e.g. a segment).

    ``frames`` are working images from :func:`prepare_frame`. Visible entries
    whose keyframe falls inside the run become anchors at the nearest frame;
    ``exclude_ids`` removes anchors (leave-one-out evaluation).
    """
    if len(frame_refs) != len(frames):
        raise ValueError("frame_refs and frames must have the same length")
    if not frame_refs:
        return []
    times = [ref.source_time_sec for ref in frame_refs]
    first, last = times[0], times[-1]
    anchors: list[_Anchor] = []
    for entry in manifest.entries:
        if (
            entry.status is not HoopStatus.VISIBLE
            or entry.id in exclude_ids
            or not first <= entry.keyframe_sec <= last
        ):
            continue
        assert entry.box is not None and entry.side is not None
        index = min(range(len(times)), key=lambda i: abs(times[i] - entry.keyframe_sec))
        anchors.append(_Anchor(entry.id, index, entry.side, entry.box))
    anchors.sort(key=lambda a: a.frame_index)
    hidden = [
        (entry := manifest.entry_at(t)) is not None
        and entry.status is HoopStatus.NOT_VISIBLE
        for t in times
    ]
    keyframes = {a.frame_index: a for a in anchors}

    candidates: list[list[_Candidate]] = [[] for _ in frames]
    for position, anchor in enumerate(anchors):
        if progress is not None:
            progress(f"anchor {anchor.entry_id} ({position + 1}/{len(anchors)})")
        for step in (1, -1):
            indices: list[int] = []
            index = anchor.frame_index + step
            while 0 <= index < len(frames) and not hidden[index]:
                if index in keyframes:
                    break
                indices.append(index)
                index += step
            for i, candidate in _run_pass(frames, anchor, indices, config).items():
                candidates[i].append(candidate)

    records: list[HoopTrackFrame] = []
    for index, ref in enumerate(frame_refs):
        manual = manifest.entry_at(ref.source_time_sec)
        fields: dict = {
            "decode_index": ref.decode_index,
            "source_time_sec": ref.source_time_sec,
            "manual_entry_id": manual.id if manual is not None else None,
        }
        if hidden[index]:
            assert manual is not None
            records.append(
                HoopTrackFrame(
                    **fields, status=TrackStatus.NOT_VISIBLE, anchor_id=manual.id
                )
            )
            continue
        box: Roi | None = None
        if index in keyframes:
            anchor = keyframes[index]
            box = anchor.box
            fields |= {
                "status": TrackStatus.ANNOTATED,
                "side": anchor.side,
                "box": box,
                "score": 1.0,
                "anchor_score": 1.0,
                "anchor_id": anchor.entry_id,
            }
        else:
            # Nearer anchor first: its failure reason is the one reported.
            ordered = sorted(
                candidates[index], key=lambda c: abs(c.anchor.frame_index - index)
            )
            chosen, reason = _resolve(ordered, config)
            if chosen is None:
                fields |= {"status": TrackStatus.UNKNOWN, "reason": reason}
            else:
                assert chosen.box is not None
                box = _rounded_roi(chosen.box)
                fields |= {
                    "status": TrackStatus.PROPAGATED,
                    "side": chosen.anchor.side,
                    "box": box,
                    "score": round(chosen.score or 0.0, 4),
                    "anchor_score": round(chosen.anchor_score or 0.0, 4),
                    "anchor_id": chosen.anchor.entry_id,
                    "reacquired": chosen.reacquired,
                }
        if box is not None and manual is not None and manual.box is not None:
            fields["offset_from_manual_px"] = round(
                _distance(_centre(box), _centre(manual.box)), 1
            )
        records.append(HoopTrackFrame(**fields))
    return records
