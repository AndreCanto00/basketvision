"""Confirmed player list (TASK 027, D038).

``player_list.json`` is the user's confirmation of the proposal of
``players enrol``: which team cluster is which roster team, which jersey
(light / dark, by the ring around the number box) each team wears, and the
jersey numbers of each team seen in the enrolment span. Bound to the
``enrolment.json`` it confirms by SHA-256. A gitignored annotation under
``data/annotations/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError, model_validator

from basketvision.annotation.schema import (
    ID_PATTERN,
    JERSEY_NUMBER_PATTERN,
    SourceVideo,
    StrictModel,
)
from basketvision.errors import BasketVisionError
from basketvision.utils.files import atomic_write_text


class PlayerListStorageError(BasketVisionError):
    """Raised when the player list cannot be loaded or stored."""


class ListedTeam(StrictModel):
    team_id: str = Field(pattern=ID_PATTERN)
    cluster: int = Field(ge=0)
    jersey: Literal["light", "dark"]
    numbers: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_numbers(self) -> ListedTeam:
        import re

        for number in self.numbers:
            if not re.match(JERSEY_NUMBER_PATTERN, number):
                raise ValueError(f"invalid jersey number '{number}'")
        if len(set(self.numbers)) != len(self.numbers):
            raise ValueError("duplicate numbers in a team")
        return self


class PlayerList(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    source_video: SourceVideo
    enrolment_path: str = Field(min_length=1)
    enrolment_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    enrolment_span_sec: tuple[float, float]
    teams: list[ListedTeam] = Field(min_length=2, max_length=2)
    # Numbers not in the list: "new" when read consistently later (D038).
    new_players: Literal["add_when_consistent"] = "add_when_consistent"
    confirmed_by: str = Field(min_length=1)
    confirmed_on: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    notes: str = Field(default="", max_length=4000)

    @model_validator(mode="after")
    def distinct(self) -> PlayerList:
        a, b = self.teams
        if a.team_id == b.team_id or a.cluster == b.cluster or a.jersey == b.jersey:
            raise ValueError("the two teams need distinct IDs, clusters and jerseys")
        return self

    def team_of_cluster(self, cluster: int | None) -> str | None:
        return next((t.team_id for t in self.teams if t.cluster == cluster), None)

    def team_of_jersey(self, jersey: str) -> str | None:
        return next((t.team_id for t in self.teams if t.jersey == jersey), None)

    def team(self, team_id: str) -> ListedTeam | None:
        return next((t for t in self.teams if t.team_id == team_id), None)


def load_player_list(path: str | Path, source_video: SourceVideo) -> PlayerList:
    file = Path(path)
    try:
        players = PlayerList.model_validate_json(file.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise PlayerListStorageError(
            f"Unable to load a valid player list from '{file}': {exc}"
        ) from exc
    if players.source_video.id != source_video.id:
        raise PlayerListStorageError(f"'{file}' belongs to a different source video.")
    return players


def save_player_list(players: PlayerList, path: str | Path) -> Path:
    destination = Path(path)
    try:
        atomic_write_text(destination, players.model_dump_json(indent=1) + "\n")
    except OSError as exc:
        raise PlayerListStorageError(f"Unable to save '{destination}': {exc}") from exc
    return destination
