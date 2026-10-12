"""Resolution of required system executables."""

from __future__ import annotations

import shutil


def resolve_executable(executable: str, error_type: type[Exception]) -> str:
    """Return the absolute path of an executable or raise ``error_type``."""
    resolved = shutil.which(executable)
    if resolved is None:
        raise error_type(
            f"Required executable '{executable}' was not found on PATH. "
            "Install FFmpeg/ffprobe and retry."
        )
    return resolved
