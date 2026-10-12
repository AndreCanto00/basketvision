from __future__ import annotations

import logging

import pytest

from basketvision.cli import main
from basketvision.utils.logging import configure_logging


def test_help_exits_successfully_and_describes_cli(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "usage: basketvision" in output
    assert "--version" in output
    assert "--verbose" in output


def test_no_arguments_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage: basketvision" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("verbosity", "expected_level"),
    [(0, logging.WARNING), (1, logging.INFO), (2, logging.DEBUG)],
)
def test_logging_verbosity(verbosity: int, expected_level: int) -> None:
    configure_logging(verbosity)
    assert logging.getLogger().level == expected_level



def test_cli_reports_domain_errors_without_traceback(
    tmp_path, capsys
) -> None:
    exit_code = main(
        ["video", "inspect", str(tmp_path / "missing.mp4"), "--out", str(tmp_path)]
    )

    assert exit_code == 2
    assert "error: Input video does not exist" in capsys.readouterr().err
