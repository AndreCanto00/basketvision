"""Resolution of required system executables."""

from __future__ import annotations

import shutil
import subprocess


def resolve_executable(executable: str, error_type: type[Exception]) -> str:
    """Return the absolute path of an executable or raise ``error_type``."""
    resolved = shutil.which(executable)
    if resolved is None:
        raise error_type(
            f"Required executable '{executable}' was not found on PATH. "
            "Install FFmpeg/ffprobe and retry."
        )
    return resolved


def tool_version(executable: str, error_type: type[Exception]) -> str:
    """First line of ``<executable> -version`` (FFmpeg and ffprobe style)."""
    completed = subprocess.run(
        [executable, "-version"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if completed.returncode != 0 or not completed.stdout:
        raise error_type(f"Unable to read the version of '{executable}'.")
    return completed.stdout.splitlines()[0].strip()
