from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from basketvision.cli import main


@pytest.fixture
def synthetic_mp4(tmp_path: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required to generate the synthetic MP4 fixture")

    destination = tmp_path / "synthetic.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=25",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=1000:sample_rate=48000",
            "-t",
            "1",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(destination),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return destination


def test_inspect_synthetic_mp4_writes_expected_report(
    synthetic_mp4: Path,
    tmp_path: Path,
) -> None:
    output_directory = tmp_path / "report"

    assert (
        main(["video", "inspect", str(synthetic_mp4), "--out", str(output_directory)])
        == 0
    )

    report_path = output_directory / "video_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["schema_version"] == "1.0"
    assert report["source_video"]["path"] == synthetic_mp4.as_posix()
    assert len(report["source_video"]["sha256"]) == 64
    assert report["source_video"]["duration_sec"] == pytest.approx(1.0, abs=0.05)
    video = report["probe"]["video_stream"]
    assert video["codec_name"] == "h264"
    assert video["width_px"] == 160
    assert video["height_px"] == 120
    assert video["nominal_frame_rate"]["value"] == pytest.approx(25.0)
    assert video["timing"]["time_base"] is not None
    assert report["probe"]["has_audio"] is True
    assert report["probe"]["audio_streams"][0]["codec_name"] == "aac"


def test_inspect_rejects_invalid_mp4_with_clear_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    invalid = tmp_path / "invalid.mp4"
    invalid.write_bytes(b"not a media container")

    result = main(["video", "inspect", str(invalid), "--out", str(tmp_path / "out")])

    assert result == 2
    error = capsys.readouterr().err
    assert "Unable to inspect" in error
    assert "supported MP4" in error


def test_inspect_refuses_to_overwrite_report(
    synthetic_mp4: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_directory = tmp_path / "report"
    arguments = [
        "video",
        "inspect",
        str(synthetic_mp4),
        "--out",
        str(output_directory),
    ]
    assert main(arguments) == 0

    assert main(arguments) == 2
    assert "refusing to overwrite" in capsys.readouterr().err
