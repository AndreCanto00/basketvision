from __future__ import annotations

import pytest

from basketvision.video.segments import SegmentExtractionError, TimeMapping


def test_time_mapping_roundtrip_and_boundaries() -> None:
    mapping = TimeMapping(source_start_sec=4.0, source_end_sec=64.0)

    assert mapping.duration_sec == 60.0
    assert mapping.local_to_source(0.0) == 4.0
    assert mapping.local_to_source(60.0) == 64.0
    assert mapping.source_to_local(4.0) == 0.0
    assert mapping.source_to_local(64.0) == 60.0
    assert mapping.source_to_local(mapping.local_to_source(12.345)) == pytest.approx(
        12.345
    )


@pytest.mark.parametrize("local_time_sec", [-0.001, 60.001, float("nan")])
def test_time_mapping_rejects_local_time_outside_clip(local_time_sec: float) -> None:
    mapping = TimeMapping(source_start_sec=4.0, source_end_sec=64.0)

    with pytest.raises(SegmentExtractionError, match="Local time"):
        mapping.local_to_source(local_time_sec)


@pytest.mark.parametrize("source_time_sec", [3.999, 64.001, float("inf")])
def test_time_mapping_rejects_source_time_outside_clip(
    source_time_sec: float,
) -> None:
    mapping = TimeMapping(source_start_sec=4.0, source_end_sec=64.0)

    with pytest.raises(SegmentExtractionError, match="Source time"):
        mapping.source_to_local(source_time_sec)


@pytest.mark.parametrize(
    ("start_sec", "end_sec"),
    [(-1.0, 1.0), (1.0, 1.0), (2.0, 1.0), (0.0, float("nan"))],
)
def test_time_mapping_rejects_invalid_bounds(
    start_sec: float,
    end_sec: float,
) -> None:
    with pytest.raises(SegmentExtractionError, match="bounds"):
        TimeMapping(source_start_sec=start_sec, source_end_sec=end_sec)
