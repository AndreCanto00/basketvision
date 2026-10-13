from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from basketvision.annotation.roster import (
    RosterManifest,
    RosterPlayer,
    RosterStorageError,
    RosterTeam,
    format_players,
    load_roster,
    parse_players,
    player_id_for,
    remove_team,
    save_roster_atomic,
    upsert_team,
)
from basketvision.annotation.schema import SourceVideo

SOURCE = SourceVideo(id="source123", path="data/raw/game.mp4", duration_sec=175.0)


def _team(team_id: str = "home", name: str = "Home", **values) -> RosterTeam:
    return RosterTeam(team_id=team_id, name=name, jersey_colors="white", **values)


def _roster() -> RosterManifest:
    return RosterManifest(
        source_video=SOURCE,
        teams=[
            _team(players=[RosterPlayer(number="7", name="Ann"), {"number": "00"}]),
            _team("away", "Away"),
        ],
    )


def test_roster_accepts_two_teams_with_optional_players() -> None:
    roster = _roster()
    assert roster.is_complete
    assert roster.team("home").player("00").name is None
    assert roster.team("away").players == []
    assert not RosterManifest(source_video=SOURCE, teams=[_team()]).is_complete


@pytest.mark.parametrize(
    "teams",
    [
        [_team(), _team("away"), _team("third", "Third")],
        [_team(), _team("home", "Other")],
        [_team(), _team("away", " home ")],
    ],
    ids=["three teams", "duplicate id", "duplicate name"],
)
def test_roster_rejects_invalid_team_sets(teams: list[RosterTeam]) -> None:
    with pytest.raises(ValidationError):
        RosterManifest(source_video=SOURCE, teams=teams)


@pytest.mark.parametrize(
    "values",
    [
        {"team_id": "bad id"},
        {"name": ""},
        {"jersey_colors": ""},
        {"players": [{"number": "7"}, {"number": "7", "name": "Bob"}]},
        {"players": [{"number": "100"}]},
        {"players": [{"number": "7a"}]},
    ],
)
def test_team_validation(values: dict) -> None:
    payload = {"team_id": "home", "name": "Home", "jersey_colors": "white"}
    with pytest.raises(ValidationError):
        RosterTeam(**(payload | values))


def test_jersey_numbers_are_text_so_zero_and_double_zero_differ() -> None:
    team = _team(players=[{"number": "0"}, {"number": "00"}])
    assert [p.number for p in team.players] == ["0", "00"]


def test_player_id_needs_team_and_number() -> None:
    assert player_id_for("home", "7") == "home#7"
    assert player_id_for("home", None) is None
    assert player_id_for(None, "7") is None


def test_check_shooter_against_roster() -> None:
    roster = _roster()
    roster.check_shooter(None, None)
    roster.check_shooter("home", None)
    roster.check_shooter("home", "23")  # numbers outside the list are allowed
    roster.check_shooter("home", "7", "Ann")
    for args in [
        ("visitors", None),
        ("home", "7", "Bob"),
        ("home", "23", "Ann"),
        ("home", None, "Ann"),
        (None, None, "Ann"),
    ]:
        with pytest.raises(ValueError):
            roster.check_shooter(*args)


def test_parse_and_format_players_round_trip() -> None:
    players = parse_players("7 Ann Lee\n\n  00  \n12 Bo")
    assert [(p.number, p.name) for p in players] == [
        ("7", "Ann Lee"),
        ("00", None),
        ("12", "Bo"),
    ]
    assert parse_players(format_players(players)) == players
    with pytest.raises(ValueError, match="line 2"):
        parse_players("7 Ann\nseven Bob")


def test_storage_round_trip_and_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "annotations" / "roster.json"
    empty = load_roster(path, SOURCE)
    assert empty.teams == [] and not path.exists()

    roster = upsert_team(empty, _team("away", "Away"))
    roster = upsert_team(roster, _team())
    assert [t.team_id for t in roster.teams] == ["away", "home"]
    save_roster_atomic(roster, path)
    assert load_roster(path, SOURCE) == roster

    renamed = upsert_team(roster, _team(name="Home renamed"))
    assert renamed.team("home").name == "Home renamed"
    assert [t.team_id for t in remove_team(renamed, "away").teams] == ["home"]


def test_load_rejects_other_video_and_invalid_file(tmp_path: Path) -> None:
    path = tmp_path / "roster.json"
    save_roster_atomic(_roster(), path)
    other = SourceVideo(id="other", path="x.mp4", duration_sec=175.0)
    with pytest.raises(RosterStorageError, match="different source video"):
        load_roster(path, other)
    path.write_text('{"schema_version": "1.0"}', encoding="utf-8")
    with pytest.raises(RosterStorageError):
        load_roster(path, SOURCE)
