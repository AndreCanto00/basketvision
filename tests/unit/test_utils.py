import hashlib
from pathlib import Path

import pytest

from basketvision.errors import BasketVisionError
from basketvision.utils.files import atomic_write_text, sha256_file
from basketvision.utils.parsing import optional_float, optional_int
from basketvision.utils.process import resolve_executable


def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    payload = b"basketvision" * 200_000
    target = tmp_path / "blob.bin"
    target.write_bytes(payload)

    assert sha256_file(target) == hashlib.sha256(payload).hexdigest()


def test_atomic_write_text_replaces_without_leftovers(tmp_path: Path) -> None:
    destination = tmp_path / "nested" / "out.json"
    atomic_write_text(destination, "first\n")
    atomic_write_text(destination, "second\n")

    assert destination.read_text(encoding="utf-8") == "second\n"
    assert [path.name for path in destination.parent.iterdir()] == ["out.json"]


def test_atomic_write_text_cleans_temporary_file_on_failure(tmp_path: Path) -> None:
    destination = tmp_path / "target"
    destination.mkdir()

    with pytest.raises(OSError):
        atomic_write_text(destination, "cannot replace a directory\n")
    assert list(destination.parent.glob(".target.*.tmp")) == []


@pytest.mark.parametrize("value", [None, "", "N/A", "abc"])
def test_optional_parsers_return_none_for_unusable_values(value: object) -> None:
    assert optional_int(value) is None
    assert optional_float(value) is None


def test_optional_parsers_convert_numeric_text() -> None:
    assert optional_int("42") == 42
    assert optional_float("1/1") is None
    assert optional_float("0.5") == 0.5


def test_resolve_executable_raises_requested_error_type() -> None:
    class ToolError(BasketVisionError):
        pass

    with pytest.raises(ToolError, match="not found on PATH"):
        resolve_executable("basketvision-no-such-tool", ToolError)
