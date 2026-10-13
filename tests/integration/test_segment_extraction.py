from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from basketvision.annotation.schema import (
    Difficulty,
    Segment,
    SegmentManifest,
    SelectionMode,
    SourceVideo,
)
from basketvision.annotation.storage import save_manifest_atomic
from basketvision.cli import main
from basketvision.video.metadata import inspect_video


@pytest.fixture
def extraction_input(tmp_path: Path) -> tuple[Path, Path]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required to generate the extraction fixture")

    source = tmp_path / "source.mp4"
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=96x64:rate=10:duration=61",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=1000:sample_rate=48000:duration=61",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-g",
            "100",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(source),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    report = inspect_video(source)
    report_source = report["source_video"]
    manifest = SegmentManifest(
        selection_mode=SelectionMode.SHORT_VIDEO_PILOT,
        source_video=SourceVideo(
            id=report_source["id"],
            path=report_source["path"],
            duration_sec=report_source["duration_sec"],
        ),
        segments=[
            Segment(
                id="pilot",
                start_sec=0.5,
                end_sec=60.5,
                difficulty=Difficulty.EASY,
                notes="synthetic integration fixture",
            )
        ],
    )
    manifest_path = tmp_path / "segments.json"
    save_manifest_atomic(manifest, manifest_path)
    return source, manifest_path


def test_precise_extraction_preserves_audio_and_time_mapping(
    extraction_input: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    source, selection_manifest = extraction_input
    output = tmp_path / "extracted"

    assert (
        main(
            [
                "video",
                "extract",
                str(source),
                "--segments",
                str(selection_manifest),
                "--out",
                str(output),
            ]
        )
        == 0
    )

    segment = output / "pilot.mp4"
    extraction = json.loads(
        (output / "segments_manifest.json").read_text(encoding="utf-8")
    )
    record = extraction["segments"][0]
    assert segment.is_file()
    assert extraction["tool"]["mode"] == "precise"
    assert extraction["tool"]["settings"]["crf"] == 18
    assert extraction["tool"]["settings"]["fps_mode"] == "passthrough"
    assert record["source_start_sec"] == 0.5
    assert record["source_end_sec"] == 60.5
    assert record["time_mapping"]["source_origin_sec"] == 0.5
    assert record["time_mapping"]["media_pts_origin_sec"] >= 0.0
    assert (
        record["output"]["media_start_time_sec"]
        == (record["time_mapping"]["media_pts_origin_sec"])
    )
    assert (
        "media_pts_sec - media_pts_origin_sec"
        in (record["time_mapping"]["media_pts_to_source"])
    )
    assert record["output"]["duration_sec"] == pytest.approx(60.0, abs=0.1)
    assert abs(record["output"]["duration_error_sec"]) <= 0.1
    assert record["output"]["video_codec"] == "h264"
    assert record["output"]["has_audio"] is True
    assert record["extraction"]["boundary_accuracy"] == "frame_accurate_reencode"
    assert record["extraction"]["duration_check"] == "passed"


def test_extract_command_refuses_existing_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "existing"
    output.mkdir()

    result = main(
        [
            "video",
            "extract",
            str(tmp_path / "missing.mp4"),
            "--segments",
            str(tmp_path / "missing.json"),
            "--out",
            str(output),
        ]
    )

    assert result == 2
    assert "refusing to overwrite" in capsys.readouterr().err


def test_stream_copy_is_explicitly_marked_keyframe_limited(
    extraction_input: tuple[Path, Path],
    tmp_path: Path,
) -> None:
    source, selection_manifest = extraction_input
    output = tmp_path / "copied"

    assert (
        main(
            [
                "video",
                "extract",
                str(source),
                "--segments",
                str(selection_manifest),
                "--out",
                str(output),
                "--mode",
                "stream-copy",
            ]
        )
        == 0
    )

    extraction = json.loads(
        (output / "segments_manifest.json").read_text(encoding="utf-8")
    )
    record = extraction["segments"][0]
    assert extraction["tool"]["mode"] == "stream-copy"
    assert extraction["tool"]["settings"] == {
        "audio_codec": "copy",
        "video_codec": "copy",
    }
    assert record["extraction"]["boundary_accuracy"] == ("keyframe_limited_stream_copy")
    assert record["extraction"]["duration_tolerance_sec"] is None
    assert record["extraction"]["duration_check"] == "not_applicable"
