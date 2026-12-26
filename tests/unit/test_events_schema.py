from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from basketvision.annotation.roster import RosterManifest
from basketvision.events.schema import EventsManifest

EXAMPLE = Path(__file__).parents[2] / "tests" / "fixtures" / "events_1_0.json"


def _shooter(**values) -> dict:
    return {
        "track_id": 4,
        "team_id": "home",
        "jersey_number": "7",
        "player_name": None,
        "method": "nearest_track_to_ball",
        "attribution_score": 0.7,
        "team_score": 0.9,
        "jersey_score": None,
        "evidence_frames": [
            {
                "decode_index": 10,
                "source_time_sec": 18.2,
                "player_box_xyxy": [1, 2, 30, 90],
            }
        ],
        "provenance": [{"stage": "shooter_attribution"}],
    } | values


def _event(**values) -> dict:
    return {
        "id": "ev_0001", "status": "made", "segment_id": "s", "candidate_id": "c",
        "rim_crossing_sec": 19.5, "anchor_sec": 19.5,
        "anchor_type": "observed_rim_crossing", "event_score": 0.8,
        "reasons": ["r"], "evidence": [], "provenance": [{"stage": "t"}],
        "clip": {"start_sec": 14.5, "end_sec": 21.5},
    } | values  # fmt: skip


def _manifest(version: str, *events: dict) -> dict:
    return {
        "schema_version": version,
        "source_video": {"id": "v", "path": "v.mp4", "duration_sec": 100},
        "run": {
            "id": "run_x",
            "created_at_utc": "now",
            "config_snapshot": "c.yaml",
            "inputs": [{"path": "s.json", "sha256": "f" * 64}],
        },
        "events": list(events),
    }


def test_schema_1_1_event_with_shooter_mirrors_team_and_player() -> None:
    event = _event(shooter=_shooter(), team_id="home", player_id="home#7")
    manifest = EventsManifest.model_validate(_manifest("1.1", event))
    shooter = manifest.events[0].shooter
    assert shooter is not None and shooter.player_id == "home#7"
    assert shooter.score_is_calibrated_probability is False
    assert manifest.events[0].points is None
    reloaded = EventsManifest.model_validate_json(manifest.model_dump_json())
    assert reloaded == manifest


def test_schema_1_1_allows_null_shooter_and_partial_shooters() -> None:
    no_team = _shooter(team_id=None, jersey_number=None, team_score=None)
    team_only = _shooter(jersey_number=None)
    manifest = EventsManifest.model_validate(
        _manifest(
            "1.1",
            _event(),
            _event(
                id="ev_0002",
                anchor_sec=30.0,
                rim_crossing_sec=30.0,
                clip={"start_sec": 25.0, "end_sec": 32.0},
                shooter=no_team,
            ),
            _event(
                id="ev_0003",
                anchor_sec=40.0,
                rim_crossing_sec=40.0,
                clip={"start_sec": 35.0, "end_sec": 42.0},
                shooter=team_only,
                team_id="home",
            ),
        )
    )
    assert [e.shooter is None for e in manifest.events] == [True, False, False]
    assert [e.player_id for e in manifest.events] == [None, None, None]
    assert '"shooter":null' in manifest.model_dump_json()


@pytest.mark.parametrize(
    ("event", "message"),
    [
        (_event(team_id="home"), "mirror the shooter"),
        (_event(shooter=_shooter()), "mirror the shooter"),
        (_event(shooter=_shooter(), team_id="home", player_id="home#8"), "mirror"),
        (
            _event(
                shooter=_shooter(track_id=None, team_id=None, jersey_number=None),
            ),
            "use shooter null",
        ),
        (
            _event(
                shooter=_shooter(jersey_number=None, player_name="Ann"),
                team_id="home",
            ),
            "player name",
        ),
        (
            _event(
                shooter=_shooter(jersey_score=0.5, jersey_number=None),
                team_id="home",
            ),
            "jersey_score",
        ),
        (
            _event(
                shooter=_shooter(evidence_frames=[]), team_id="home", player_id="home#7"
            ),
            "evidence_frames",
        ),
        (
            _event(
                shooter=_shooter(score_is_calibrated_probability=True),
                team_id="home",
                player_id="home#7",
            ),
            "score_is_calibrated_probability",
        ),
        (_event(points=2), "points"),
    ],
)
def test_schema_1_1_rejects_inconsistent_shooters(event: dict, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        EventsManifest.model_validate(_manifest("1.1", event))


def test_schema_1_0_has_no_shooter_and_keeps_its_bytes() -> None:
    legacy = EventsManifest.model_validate(_manifest("1.0", _event()))
    assert '"shooter"' not in legacy.model_dump_json()
    with pytest.raises(ValidationError, match=r"schema 1\.1"):
        EventsManifest.model_validate(
            _manifest(
                "1.0", _event(shooter=_shooter(), team_id="home", player_id="home#7")
            )
        )
    with pytest.raises(ValidationError):
        EventsManifest.model_validate(_manifest("1.2", _event()))


def test_committed_1_0_example_reloads_byte_identical() -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    manifest = EventsManifest.model_validate_json(text)
    assert manifest.schema_version == "1.0"
    assert manifest.model_dump_json(indent=1) + "\n" == text


def test_default_writer_version_stays_1_0() -> None:
    payload = _manifest("1.0", _event())
    del payload["schema_version"]
    assert EventsManifest.model_validate(payload).schema_version == "1.0"


def test_shooter_values_checked_against_roster() -> None:
    roster = RosterManifest.model_validate(
        {
            "source_video": {"id": "v", "path": "v.mp4", "duration_sec": 100},
            "teams": [
                {
                    "team_id": "home",
                    "name": "Home",
                    "jersey_colors": "white",
                    "players": [{"number": "7", "name": "Ann"}],
                },
                {"team_id": "away", "name": "Away", "jersey_colors": "blue"},
            ],
        }
    )
    event = _event(
        shooter=_shooter(player_name="Ann"), team_id="home", player_id="home#7"
    )
    shooter = EventsManifest.model_validate(_manifest("1.1", event)).events[0].shooter
    roster.check_shooter(shooter.team_id, shooter.jersey_number, shooter.player_name)
    with pytest.raises(ValueError, match="not in the roster"):
        roster.check_shooter("visitors", "7")
