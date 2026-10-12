"""Base error type for failures the CLI reports without a traceback."""

from __future__ import annotations


class BasketVisionError(RuntimeError):
    """Raised for expected, user-actionable failures."""
