from __future__ import annotations

from pathlib import Path

import pytest

from basketvision.video.metadata import VideoInspectionError, build_video_report


def test_build_video_report_preserves_timing_rates_rotation_and_audio() -> None:
    payload = {
        "streams": [
            {
                "index": 0,
                "codec_type": "video",
                "codec_name": "h264",
                "codec_long_name": "H.264",
                "profile": "High",
                "level": 40,
                "pix_fmt": "yuv420p",
                "width": 1920,
                "height": 1080,
                "coded_width": 1920,
                "coded_height": 1088,
                "r_frame_rate": "30000/1001",
                "avg_frame_rate": "2997/100",
                "nb_frames": "300",
                "time_base": "1/30000",
                "start_pts": 0,
                "start_time": "0.000000",
                "duration_ts": 300300,
                "duration": "10.010000",
                "side_data_list": [{"rotation": -90}],
            },
            {
                "index": 1,
                "codec_type": "audio",
                "codec_name": "aac",
                "sample_fmt": "fltp",
                "sample_rate": "48000",
                "channels": 2,
                "channel_layout": "stereo",
                "time_base": "1/48000",
                "start_pts": 0,
                "duration_ts": 480480,
                "duration": "10.010000",
            },
        ],
        "format": {
            "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
            "format_long_name": "QuickTime / MOV",
            "start_time": "0.000000",
            "duration": "10.010000",
            "bit_rate": "2500000",
            "tags": {"major_brand": "isom", "compatible_brands": "isomiso2"},
        },
    }

    report = build_video_report(
        payload,
        source_path=Path("data/raw/game.mp4"),
        sha256="a" * 64,
        size_bytes=1234,
        ffprobe_version="ffprobe version test",
    )

    assert report["source_video"]["id"] == "a" * 16
    assert report["source_video"]["duration_sec"] == pytest.approx(10.01)
    video = report["probe"]["video_stream"]
    assert video["width_px"] == 1920
    assert video["height_px"] == 1080
    assert video["nominal_frame_rate"]["value"] == pytest.approx(29.97003)
    assert video["average_frame_rate"]["raw"] == "2997/100"
    assert video["rotation_degrees"] == -90
    assert video["timing"]["time_base"] == "1/30000"
    assert report["probe"]["has_audio"] is True
    assert report["probe"]["audio_streams"][0]["sample_rate_hz"] == 48000
    assert report["probe"]["format"]["major_brand"] == "isom"


def test_build_video_report_rejects_payload_without_video() -> None:
    payload = {
        "streams": [{"index": 0, "codec_type": "audio", "codec_name": "aac"}],
        "format": {},
    }

    with pytest.raises(VideoInspectionError, match="no video stream"):
        build_video_report(
            payload,
            source_path=Path("audio.mp4"),
            sha256="b" * 64,
            size_bytes=10,
            ffprobe_version="ffprobe version test",
        )


def test_build_video_report_rejects_non_mp4_container() -> None:
    payload = {
        "streams": [
            {
                "index": 0,
                "codec_type": "video",
                "codec_name": "h264",
                "width": 320,
                "height": 240,
            }
        ],
        "format": {"format_name": "matroska,webm", "duration": "1.0"},
    }

    with pytest.raises(VideoInspectionError, match="container is not MP4"):
        build_video_report(
            payload,
            source_path=Path("renamed.mp4"),
            sha256="c" * 64,
            size_bytes=10,
            ffprobe_version="ffprobe version test",
        )
