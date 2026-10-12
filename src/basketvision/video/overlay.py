"""Write debug-visualization MP4s from RGB frames (not for highlight export)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from PIL import Image

from basketvision.errors import BasketVisionError
from basketvision.utils.process import resolve_executable


class OverlayVideoError(BasketVisionError):
    """Raised when an overlay video cannot be encoded."""


def even_size(value: float) -> int:
    """H.264 with yuv420p needs even dimensions."""
    return max(2, round(value / 2) * 2)


class OverlayWriter:
    """Pipe RGB frames into an H.264 MP4 at a nominal constant rate.

    Timing in the file is nominal; callers draw the real PTS time on frames.
    """

    def __init__(self, path: Path, width: int, height: int, fps: float) -> None:
        ffmpeg = resolve_executable("ffmpeg", OverlayVideoError)
        self.width, self.height = width, height
        self.process = subprocess.Popen(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "pipe:0",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )  # fmt: skip

    def write(self, image: Image.Image) -> None:
        if image.size != (self.width, self.height):
            raise OverlayVideoError(
                f"Frame size {image.size} differs from {self.width}x{self.height}."
            )
        assert self.process.stdin is not None
        self.process.stdin.write(image.convert("RGB").tobytes())

    def close(self) -> None:
        assert self.process.stdin is not None and self.process.stderr is not None
        self.process.stdin.close()
        error = self.process.stderr.read().decode("utf-8", errors="replace")
        if self.process.wait() != 0:
            raise OverlayVideoError(f"Overlay encoding failed: {error.strip()}")
