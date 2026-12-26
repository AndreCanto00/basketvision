from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from basketvision.export.debug_video import (
    SHOOTER,
    TEAMS,
    DebugVideoError,
    _players,
    draw_frame,
    frame_annotations,
    player_tag,
)
from basketvision.utils.files import sha256_file

FIELDS = ["decode_index", "source_time_sec", "box_xyxy", "class_name",
          "detection_confidence", "team_id", "number", "status"]  # fmt: skip


def _refs(tmp_path: Path) -> list[dict[str, str]]:
    def track(track_id, team, number, status, box):
        points = [[i, i / 10, box, "player", 0.9, team, number, status]
                  for i in range(3)]  # fmt: skip
        return {"track_id": track_id, "points": points}

    points = tmp_path / "tracked_points.json"
    points.write_text(json.dumps({"point_fields": FIELDS, "tracks": [
        track(1, "team_a", "2", "confirmed", [20, 60, 60, 120]),
        track(2, "team_b", None, "no_number", [100, 60, 140, 120]),
        track(3, None, None, "no_team", [150, 60, 170, 120]),
    ]}))  # fmt: skip
    shooters = tmp_path / "shooters.json"
    shooters.write_text(json.dumps({"inputs": {
        "tracked_points_path": str(points),
        "tracked_points_sha256": sha256_file(points),
    }}))  # fmt: skip
    return [{"path": str(shooters), "sha256": sha256_file(shooters)}]


def test_player_tags() -> None:
    def tag(team, number, status):
        return player_tag({"team_id": team, "number": number, "status": status})

    assert tag("team_a", "2", "confirmed") == "A 2"
    assert tag("team_b", "00", "carried") == "~B 00"
    assert tag("team_b", None, "no_number") == "B ?"
    assert tag("referee", None, "referee") == "REF"


def test_players_and_shooter_until_the_anchor(tmp_path: Path) -> None:
    event = SimpleNamespace(
        id="ev_0001", segment_id="s", anchor_sec=0.1,
        clip=SimpleNamespace(start_sec=0.0, end_sec=1.0),
        status=SimpleNamespace(value="made"),
        anchor_type=SimpleNamespace(value="observed_rim_crossing"),
        shooter=SimpleNamespace(track_id=1, team_id="team_a", jersey_number="2"),
    )  # fmt: skip
    frames = [{"decode_index": i, "source_time_sec": i / 10, "box": None,
               "status": "missing"} for i in range(3)]  # fmt: skip
    chain = {"players": _players(_refs(tmp_path)), "segment": {"id": "s"},
             "hoop": {"frames": []}, "ball": {"frames": frames},
             "shots": {"shots": []}}  # fmt: skip
    annotations = frame_annotations(chain, SimpleNamespace(events=[event]))
    # The person without a team is not drawn; the shooter only up to the anchor.
    assert [p["track_id"] for p in annotations[0]["players"]] == [1, 2]
    assert [a["shooter_track"] for a in annotations] == [1, 1, None]

    base = Image.new("RGB", (200, 150))
    first = draw_frame(base, 1.0, {**annotations[0], "at_anchor": False}, [], "s")
    assert first.getpixel((60, 100)) == TEAMS["team_a"]
    assert first.getpixel((64, 100)) == SHOOTER
    assert first.getpixel((140, 100)) == TEAMS["team_b"]
    last = draw_frame(base, 1.0, {**annotations[2], "at_anchor": False}, [], "s")
    assert last.getpixel((64, 100)) == (0, 0, 0)


def test_changed_tracks_are_refused_and_runs_without_players_work(
    tmp_path: Path,
) -> None:
    assert _players([]) == {}
    refs = _refs(tmp_path)
    (tmp_path / "tracked_points.json").write_text("{}")
    with pytest.raises(DebugVideoError, match="changed since the run"):
        _players(refs)
