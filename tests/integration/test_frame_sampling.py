from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from basketvision.cli import main


@pytest.fixture
def synthetic_vfr_mp4(tmp_path: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required to generate the synthetic VFR fixture")

    destination = tmp_path / "synthetic_vfr.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=10:duration=3",
            "-vf",
            "select=eq(mod(n\\,5)\\,0)+eq(mod(n\\,5)\\,1)",
            "-fps_mode",
            "vfr",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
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


def test_samples_vfr_frames_with_pts_mapping_and_contact_sheet(
    synthetic_vfr_mp4: Path,
    tmp_path: Path,
) -> None:
    output = tmp_path / "sampled"

    assert (
        main(
            [
                "video",
                "frames",
                str(synthetic_vfr_mp4),
                "--every-sec",
                "0.75",
                "--out",
                str(output),
            ]
        )
        == 0
    )

    manifest = json.loads((output / "frames_manifest.json").read_text())
    assert manifest["schema_version"] == "1.0"
    assert manifest["sampling"]["selection_policy"] == (
        "first_frame_at_or_after_target"
    )
    assert manifest["sampling"]["frame_count"] == 4
    assert len(list(output.glob("frame_*.jpg"))) == 4
    assert [frame["target_time_sec"] for frame in manifest["frames"]] == [
        0.0,
        0.75,
        1.5,
        2.25,
    ]
    for frame in manifest["frames"]:
        assert frame["source_time_sec"] >= frame["target_time_sec"] - 1e-9
        assert frame["selection_offset_sec"] >= -1e-9
        assert frame["pts"] is not None
        assert frame["time_base"] is not None

    with Image.open(output / "contact_sheet.jpg") as contact_sheet:
        assert contact_sheet.format == "JPEG"
        assert contact_sheet.width > 320
        assert contact_sheet.height > 120


def test_frames_command_refuses_existing_output(
    synthetic_vfr_mp4: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "existing"
    output.mkdir()

    result = main(
        [
            "video",
            "frames",
            str(synthetic_vfr_mp4),
            "--every-sec",
            "1",
            "--out",
            str(output),
        ]
    )

    assert result == 2
    assert "refusing to overwrite" in capsys.readouterr().err


def test_samples_more_frames_than_a_flat_ffmpeg_expression_allows(
    tmp_path: Path,
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required to generate the synthetic fixture")
    source = tmp_path / "many_frames.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=50:duration=4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    output = tmp_path / "sampled"

    assert (
        main(
            [
                "video",
                "frames",
                str(source),
                "--every-sec",
                "0.025",
                "--out",
                str(output),
            ]
        )
        == 0
    )

    manifest = json.loads((output / "frames_manifest.json").read_text(encoding="utf-8"))
    assert manifest["sampling"]["frame_count"] == 160
    assert len(list(output.glob("frame_*.jpg"))) == 160
