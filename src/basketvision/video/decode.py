"""Stream selected decoded frames as RGB arrays, keyed by their PTS timeline."""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

import numpy as np

from basketvision.utils.process import resolve_executable
from basketvision.video.sampling import FramePoint, FrameSamplingError


def _index_ranges(indices: list[int]) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for index in indices:
        if ranges and index == ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], index)
        else:
            ranges.append((index, index))
    return ranges


def range_selection_expression(indices: list[int]) -> str:
    """FFmpeg ``select`` expression for sorted frame numbers.

    Consecutive runs collapse into ``between(n,a,b)`` and terms are summed as a
    balanced tree, keeping the parser's nesting depth logarithmic.
    """
    if not indices:
        raise FrameSamplingError("At least one frame must be selected.")
    if any(b <= a for a, b in pairwise(indices)):
        raise FrameSamplingError("Frame indices must be strictly increasing.")
    terms = [
        f"eq(n\\,{start})" if start == end else f"between(n\\,{start}\\,{end})"
        for start, end in _index_ranges(indices)
    ]

    def combine(items: list[str]) -> str:
        if len(items) == 1:
            return items[0]
        middle = len(items) // 2
        return f"({combine(items[:middle])}+{combine(items[middle:])})"

    return combine(terms)


def iter_frames(
    input_path: str | Path,
    points: list[FramePoint],
    *,
    width_px: int,
    height_px: int,
    ffmpeg_executable: str = "ffmpeg",
) -> Iterator[tuple[FramePoint, np.ndarray]]:
    """Yield ``(point, rgb_uint8_frame)`` for each selected frame, in order.

    ``points`` must come from :func:`read_frame_timeline` for the same file so
    that ``decode_index`` matches FFmpeg's output frame counter ``n``.
    """
    ordered = sorted(points, key=lambda point: point.decode_index)
    if not ordered:
        return
    ffmpeg = resolve_executable(ffmpeg_executable, FrameSamplingError)
    expression = range_selection_expression([p.decode_index for p in ordered])
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-noautorotate",
        "-i",
        str(input_path),
        "-map",
        "0:v:0",
        "-vf",
        f"select={expression}",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    frame_bytes = width_px * height_px * 3
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdout is not None and process.stderr is not None
    delivered = 0
    try:
        for point in ordered:
            buffer = process.stdout.read(frame_bytes)
            if len(buffer) != frame_bytes:
                break
            frame = np.frombuffer(buffer, dtype=np.uint8).reshape(
                height_px, width_px, 3
            )
            delivered += 1
            yield point, frame
    finally:
        process.stdout.close()
        stderr = process.stderr.read().decode("utf-8", errors="replace").strip()
        process.stderr.close()
        return_code = process.wait()
    if return_code != 0:
        raise FrameSamplingError(f"FFmpeg failed while decoding frames: {stderr}")
    if delivered != len(ordered):
        raise FrameSamplingError(
            f"Expected {len(ordered)} decoded frames but FFmpeg delivered {delivered}."
        )
