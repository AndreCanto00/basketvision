"""Team roster supplied by the user (TASK 023, teams/players extension).

The roster is a human annotation of one game: two teams with a free-text
description of their jersey colours and, optionally, the players' jersey
numbers and names. It is the only source of team IDs, numbers and names that
later stages may attach to a shooter; nothing is taken from the scoreboard or
from outside knowledge. Stored at ``data/annotations/roster.json`` (gitignored).
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, ValidationError, model_validator

from basketvision.annotation.schema import (
    ID_PATTERN,
    JERSEY_NUMBER_PATTERN,
    SourceVideo,
    StrictModel,
)
from basketvision.errors import BasketVisionError
from basketvision.utils.files import atomic_write_text

TEAM_COUNT = 2


class RosterStorageError(BasketVisionError):
    """Raised when a roster cannot be loaded or stored safely."""


def player_id_for(team_id: str | None, jersey_number: str | None) -> str | None:
    """Stable player ID ``<team_id>#<number>``; None unless both are known."""
    if team_id is None or jersey_number is None:
        return None
    return f"{team_id}#{jersey_number}"


class RosterPlayer(StrictModel):
    number: str = Field(pattern=JERSEY_NUMBER_PATTERN)
    name: str | None = Field(default=None, min_length=1, max_length=200)


class RosterTeam(StrictModel):
    team_id: str = Field(pattern=ID_PATTERN)
    name: str = Field(min_length=1, max_length=200)
    jersey_colors: str = Field(min_length=1, max_length=500)
    players: list[RosterPlayer] = Field(default_factory=list)

    @model_validator(mode="after")
    def unique_numbers(self) -> RosterTeam:
        numbers = [player.number for player in self.players]
        if len(numbers) != len(set(numbers)):
            raise ValueError(f"team '{self.team_id}' repeats a jersey number")
        return self

    def player(self, number: str) -> RosterPlayer | None:
        return next((p for p in self.players if p.number == number), None)


class RosterManifest(StrictModel):
    schema_version: str = Field(default="1.0", pattern=r"^1\.0$")
    source_video: SourceVideo
    teams: list[RosterTeam] = Field(default_factory=list, max_length=TEAM_COUNT)
    annotator: str = Field(default="user", min_length=1, max_length=200)

    @model_validator(mode="after")
    def unique_teams(self) -> RosterManifest:
        ids = [team.team_id for team in self.teams]
        if len(ids) != len(set(ids)):
            raise ValueError("team IDs must be unique")
        names = [team.name.strip().casefold() for team in self.teams]
        if len(names) != len(set(names)):
            raise ValueError("team names must be unique")
        return self

    @property
    def is_complete(self) -> bool:
        """Both teams entered; players stay optional."""
        return len(self.teams) == TEAM_COUNT

    def team(self, team_id: str) -> RosterTeam | None:
        return next((t for t in self.teams if t.team_id == team_id), None)

    def check_shooter(
        self,
        team_id: str | None,
        jersey_number: str | None,
        player_name: str | None = None,
    ) -> None:
        """Raise ValueError unless the values agree with this roster.

        A team must exist. A number is accepted even if the team lists no such
        player (players are optional), but a name must come from the roster.
        """
        if team_id is None:
            if player_name is not None:
                raise ValueError("a player name needs a team and a jersey number")
            return
        team = self.team(team_id)
        if team is None:
            raise ValueError(f"team '{team_id}' is not in the roster")
        if player_name is None:
            return
        player = None if jersey_number is None else team.player(jersey_number)
        if player is None or player.name != player_name:
            raise ValueError(
                f"player name '{player_name}' does not match the roster entry "
                f"for team '{team_id}' number {jersey_number!r}"
            )


def parse_players(text: str) -> list[RosterPlayer]:
    """One player per line: ``<number> [name]``; blank lines are ignored."""
    players = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        parts = line.strip().split(maxsplit=1)
        if not parts:
            continue
        name = parts[1].strip() if len(parts) == 2 else None
        try:
            players.append(RosterPlayer(number=parts[0], name=name))
        except ValidationError as exc:
            raise ValueError(
                f"line {line_number}: expected '<number 0-99> [name]', got {line!r}"
            ) from exc
    return players


def format_players(players: list[RosterPlayer]) -> str:
    return "\n".join(
        player.number if player.name is None else f"{player.number} {player.name}"
        for player in players
    )


def load_roster(path: str | Path, source_video: SourceVideo) -> RosterManifest:
    """Load the roster, or an empty one bound to ``source_video`` if missing."""
    roster_path = Path(path)
    if not roster_path.exists():
        return RosterManifest(source_video=source_video)
    try:
        roster = RosterManifest.model_validate_json(
            roster_path.read_text(encoding="utf-8")
        )
    except (OSError, ValidationError) as exc:
        raise RosterStorageError(
            f"Unable to load a valid roster from '{roster_path}': {exc}"
        ) from exc
    if roster.source_video.id != source_video.id or (
        abs(roster.source_video.duration_sec - source_video.duration_sec) > 1e-6
    ):
        raise RosterStorageError("The roster belongs to a different source video.")
    return roster


def save_roster_atomic(roster: RosterManifest, path: str | Path) -> Path:
    destination = Path(path)
    try:
        atomic_write_text(destination, roster.model_dump_json(indent=2) + "\n")
    except OSError as exc:
        raise RosterStorageError(
            f"Unable to save roster to '{destination}': {exc}"
        ) from exc
    return destination


def _with_teams(roster: RosterManifest, teams: list[RosterTeam]) -> RosterManifest:
    return RosterManifest(
        schema_version=roster.schema_version,
        source_video=roster.source_video,
        teams=sorted(teams, key=lambda item: item.team_id),
        annotator=roster.annotator,
    )


def upsert_team(roster: RosterManifest, team: RosterTeam) -> RosterManifest:
    others = [item for item in roster.teams if item.team_id != team.team_id]
    return _with_teams(roster, [*others, team])


def remove_team(roster: RosterManifest, team_id: str) -> RosterManifest:
    return _with_teams(roster, [t for t in roster.teams if t.team_id != team_id])
