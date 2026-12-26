"""Tracking with the jersey number in the loop (TASK 027, D040).

Layers, in order:

1. **Player:** the detector boxes (``players/tracking.py`` classes and NMS).
2. **Team, when possible:** the jersey colour of each box (nearest team
   cluster of the enrolment, user-confirmed) and the jersey of a clearly read
   number.
3. **Tracking:** the appearance tracker (D037: motion + jersey colour), with
   the number in the association: a box whose number is *clearly* read
   (detector, OCR and size thresholds, D040) cannot join a track holding a
   different identity, joins a track holding the same identity at a lower
   cost, and can re-link a lost track of that identity farther away and
   later. A track whose team is well established cannot take a box whose
   colour clearly says the other team.
4. **Re-check every ``every_frames`` frames:** a track takes a clear reading
   of its box at most every ``every_frames`` frames. ``confirm_readings``
   agreeing checks give it an identity; ``switch_readings`` agreeing checks
   of another identity mean the track now follows another player: the old
   identity ends at its last agreeing check, the new one starts at the first
   check of the new number, and the frames in between have no identity. An
   identity confirmed by one track is taken away from any other live track.

Identities are carried along a track before its first check and after its
last one, but never across a contradicting check. Pure functions; the video
I/O is in ``identity_track_run``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import Field, ValidationError

from basketvision.config import ConfigError, StrictConfig
from basketvision.players.appearance_tracker import (
    INFEASIBLE,
    AppearanceTracker,
    AppearanceTrackerConfig,
    _Track,
)
from basketvision.players.numbers import resolve
from basketvision.players.reid import ReidConfig, gated_distance

Identity = tuple[str, str]  # (team_id, number)


class FeaturesConfig(StrictConfig):
    # Number boxes read once for the whole video (EasyOCR, D039 variant).
    min_number_detection_confidence: float = Field(ge=0, lt=1)
    # A number box belongs to a player box when it lies inside it (IoS), and
    # only when it lies inside exactly one player box.
    min_player_ios: float = Field(gt=0, le=1)
    variant: Literal["gray", "gray_or_inverted"]


class ClearReadingConfig(StrictConfig):
    """A number counts only when well visible (D040)."""

    min_detection_confidence: float = Field(ge=0, lt=1)
    min_ocr_confidence: float = Field(ge=0, lt=1)
    min_height_px: int = Field(ge=0)


class ChecksConfig(StrictConfig):
    every_frames: int = Field(ge=1)
    confirm_readings: int = Field(ge=1)
    switch_readings: int = Field(ge=1)
    # An identity is carried at most this many frames beyond its first /
    # last agreeing check (null: up to the track ends or a contradiction).
    max_carry_frames: int | None = Field(default=None, ge=0)


class TeamGateConfig(StrictConfig):
    # A track's colour team is established after this many confident votes
    # at this share.
    min_votes: int = Field(ge=1)
    min_share: float = Field(gt=0.5, le=1)


class AssociationConfig(StrictConfig):
    identity_match_factor: float = Field(gt=0, le=1)
    relink_max_box_heights: float = Field(gt=0)
    identified_lost_buffer_frames: int = Field(ge=1)
    team_gate: TeamGateConfig


class ColourTeamConfig(StrictConfig):
    # Nearest / second-nearest cluster distance above this: no colour team.
    max_distance_ratio: float = Field(gt=0, le=1)


class NewPlayersConfig(StrictConfig):
    # A clear number of a jersey outside the list (and not one digit of a
    # listed number) read this many times in the video is a candidate...
    min_readings: int = Field(ge=1)
    # ...added when this many tracks confirm it (a first tracking pass).
    min_tracks: int = Field(default=1, ge=1)


class IdentityTrackingConfig(StrictConfig):
    schema_version: Literal["1.0"]
    tracking_config: str
    number_reading_config: str
    features: FeaturesConfig
    clear_reading: ClearReadingConfig
    checks: ChecksConfig
    association: AssociationConfig
    colour_team: ColourTeamConfig
    new_players: NewPlayersConfig
    # Appearance embeddings among same-coloured players (D045); without this
    # block the association uses the jersey colour alone (D040).
    reid: ReidConfig | None = None


def load_identity_tracking_config(path: str | Path) -> IdentityTrackingConfig:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return IdentityTrackingConfig.model_validate(payload)
    except OSError as exc:
        raise ConfigError(f"Unable to read '{config_path}': {exc}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(
            f"Invalid identity tracking config '{config_path}': {exc}"
        ) from exc


# --- clear readings ---------------------------------------------------------------


@dataclass(frozen=True)
class NumberRead:
    """The number box read inside one player box."""

    text: str | None
    ocr_confidence: float
    detection_confidence: float
    height_px: int
    jersey: str  # light / dark (ring around the number box, D039)


def is_clear(read: NumberRead | None, config: ClearReadingConfig) -> bool:
    return (
        read is not None
        and read.text is not None
        and read.detection_confidence >= config.min_detection_confidence
        and read.ocr_confidence >= config.min_ocr_confidence
        and read.height_px >= config.min_height_px
    )


def clear_identity(
    read: NumberRead | None,
    config: ClearReadingConfig,
    team_of_jersey: dict[str, str],
    allowed: dict[str, set[str]],
) -> Identity | None:
    """Team + number of a clear reading, resolved in the team's closed set."""
    if not is_clear(read, config):
        return None
    assert read is not None and read.text is not None
    team_id = team_of_jersey.get(read.jersey)
    if team_id is None:
        return None
    number = resolve([read.text], allowed.get(team_id, set()), 1, 0.0)
    return None if number is None else (team_id, number)


# --- identity of one track ---------------------------------------------------------


@dataclass
class Span:
    start: int  # frame of the first check of the run
    end: int  # frame of the last agreeing check
    identity: Identity
    end_reason: str = "open"  # open / switch / taken
    # Frame from which the identity no longer holds: the first check of the
    # next identity (switch) or the frame another track took it (taken).
    closed: int | None = None


@dataclass
class IdentityState:
    """Checks of one track and the identity they confirm."""

    checks: ChecksConfig
    history: list[tuple[int, Identity | None]] = field(default_factory=list)
    spans: list[Span] = field(default_factory=list)
    last_check: int | None = None
    _pending: Identity | None = None
    _pending_count: int = 0
    _pending_first: int = 0

    @property
    def current(self) -> Identity | None:
        if self.spans and self.spans[-1].end_reason == "open":
            return self.spans[-1].identity
        return None

    def due(self, frame: int) -> bool:
        return self.last_check is None or frame - self.last_check >= (
            self.checks.every_frames
        )

    def observe(self, frame: int, identity: Identity) -> bool:
        """Record a clear check; True when it confirms a new identity."""
        self.last_check = frame
        self.history.append((frame, identity))
        current = self.current
        if identity == current:
            self.spans[-1].end = frame
            self._pending = None
            return False
        if identity == self._pending:
            self._pending_count += 1
        else:
            self._pending, self._pending_count, self._pending_first = identity, 1, frame
        needed = (
            self.checks.confirm_readings
            if current is None
            else self.checks.switch_readings
        )
        if self._pending_count < needed:
            return False
        if current is not None:
            self.spans[-1].end_reason = "switch"
            self.spans[-1].closed = self._pending_first
        self.spans.append(Span(self._pending_first, frame, identity))
        self._pending = None
        return True

    def take_away(self, frame: int) -> None:
        """Another track confirmed this identity at ``frame``: from then on
        it is not here."""
        if self.current is not None:
            self.spans[-1].end_reason = "taken"
            self.spans[-1].closed = frame


def point_identities(
    frames: list[int], state: IdentityState, max_carry: int | None = None
) -> list[tuple[Identity | None, str]]:
    """Identity and status per tracked frame: ``confirmed`` inside a span;
    ``carried`` after a span until it closes (taken) or up to the first
    contradicting check, and before the first span back to the first
    contradicting check (both within ``max_carry`` frames); ``switch_gap``
    between a span and the next identity; else ``no_number``."""
    checks = state.history
    spans = state.spans

    def clean(start: int, end: int, identity: Identity) -> bool:
        return not any(start <= f <= end and i != identity for f, i in checks)

    out: list[tuple[Identity | None, str]] = []
    for frame in frames:
        inside = next((s for s in spans if s.start <= frame <= s.end), None)
        if inside is not None:
            out.append((inside.identity, "confirmed"))
            continue
        previous = next((s for s in reversed(spans) if s.end < frame), None)
        following = next((s for s in spans if s.start > frame), None)
        label: tuple[Identity | None, str] = (None, "no_number")
        if previous is not None and previous.end_reason == "switch":
            label = (None, "switch_gap")
        elif (
            previous is not None
            and (previous.closed is None or frame < previous.closed)
            and (max_carry is None or frame - previous.end <= max_carry)
            and clean(previous.end + 1, frame, previous.identity)
        ):
            label = (previous.identity, "carried")
        elif (
            previous is None
            and following is not None
            and (max_carry is None or following.start - frame <= max_carry)
            and clean(frame, following.start - 1, following.identity)
        ):
            label = (following.identity, "carried")
        out.append(label)
    return out


# --- tracker --------------------------------------------------------------------------


@dataclass
class _IdentityTrack(_Track):
    state: IdentityState | None = None
    colour_votes: Counter[str] = field(default_factory=Counter)


class IdentityTracker(AppearanceTracker):
    def __init__(
        self,
        tracker: AppearanceTrackerConfig,
        config: IdentityTrackingConfig,
    ) -> None:
        super().__init__(tracker)
        self.identity_config = config
        self._identities: list[Identity | None] = []
        self._teams: list[str | None] = []
        self.events: list[dict[str, object]] = []
        self.clear_reads = 0
        # Clear readings per decode index (box, "a 6"), for the overlay.
        self.readings: dict[int, list[tuple[list[int], str]]] = {}

    def _lost_buffer(self, track: _Track) -> int:
        state = getattr(track, "state", None)
        if state is not None and state.current is not None:
            return self.identity_config.association.identified_lost_buffer_frames
        return self.config.lost_buffer_frames

    def _appearance_cost(
        self, a: np.ndarray | None, b: np.ndarray | None
    ) -> float | None:
        reid = self.identity_config.reid
        if reid is None or a is None or b is None:
            return super()._appearance_cost(a, b)
        return gated_distance(
            a, b, int(np.prod(self.config.bins)),
            self.config.max_appearance_distance, reid.max_distance,
        )  # fmt: skip

    def _team(self, track: _IdentityTrack) -> str | None:
        if track.state is not None and track.state.current is not None:
            return track.state.current[0]
        gate = self.identity_config.association.team_gate
        total = sum(track.colour_votes.values())
        if total < gate.min_votes:
            return None
        team, count = track.colour_votes.most_common(1)[0]
        return team if count / total >= gate.min_share else None

    def _cost(self, track: _Track, index: int, weak: bool) -> float:
        assert isinstance(track, _IdentityTrack) and track.state is not None
        association = self.identity_config.association
        detected = self._identities[index]
        held = track.state.current
        if detected is not None and held is not None and detected != held:
            return INFEASIBLE
        team = self._team(track)
        colour = self._teams[index]
        detected_team = detected[0] if detected is not None else colour
        if team is not None and detected_team is not None and detected_team != team:
            return INFEASIBLE
        cost = super()._cost(track, index, weak)
        if detected is None or detected != held:
            return cost
        if cost >= INFEASIBLE:
            # Re-link a lost track by its number: any position within reach.
            predicted = track.predicted(self.frame, self.config.max_prediction_frames)
            box = self._boxes[index]
            height = max(predicted[3] - predicted[1], box[3] - box[1], 1.0)
            centre_a = (predicted[:2] + predicted[2:]) / 2
            centre_b = (box[:2] + box[2:]) / 2
            if weak or np.linalg.norm(centre_a - centre_b) / height > (
                association.relink_max_box_heights
            ):
                return INFEASIBLE
            return association.identity_match_factor
        return cost * association.identity_match_factor

    def update_with_identities(
        self,
        boxes: list[np.ndarray],
        confidences: list[float],
        appearances: list[np.ndarray | None],
        identities: list[Identity | None],
        teams: list[str | None],
    ) -> None:
        self._identities, self._teams = identities, teams
        before = {id(t) for t in self.tracks}
        self.update(boxes, confidences, appearances)
        checks = self.identity_config.checks
        for track in self.tracks:
            assert isinstance(track, _IdentityTrack)
            if track.state is None:
                track.state = IdentityState(checks)
            if track.last_frame != self.frame:
                continue
            index = track.detections[-1][1]
            if teams[index] is not None:
                track.colour_votes[teams[index]] += 1
            identity = identities[index]
            # Tentative tracks (not yet confirmed, maybe never) do not read:
            # they must not take an identity away from a real track.
            if (
                identity is None
                or not track.confirmed
                or not track.state.due(self.frame)
            ):
                continue
            if track.state.observe(self.frame, identity):
                self.events.append(
                    {"frame": self.frame, "track": track.local_id,
                     "identity": identity, "new_track": id(track) not in before}
                )  # fmt: skip
                for other in self.tracks:
                    assert isinstance(other, _IdentityTrack)
                    if (
                        other is not track
                        and other.state is not None
                        and other.state.current == identity
                    ):
                        other.state.take_away(self.frame)

    def _new_track(self, index: int) -> _Track:
        return _IdentityTrack(
            local_id=0,
            box=self._boxes[index],
            appearance=self._appearances[index],
            last_frame=self.frame,
            state=IdentityState(self.identity_config.checks),
        )


def colour_team(
    histogram: np.ndarray | None,
    centroids: np.ndarray,
    team_of_cluster: dict[int, str],
    max_distance_ratio: float,
) -> str | None:
    from basketvision.players.identity import hellinger, nearest_cluster

    if histogram is None:
        return None
    cluster = nearest_cluster(hellinger(histogram), centroids, max_distance_ratio)
    return None if cluster is None else team_of_cluster.get(cluster)


def candidate_numbers(
    reads: list[NumberRead],
    config: IdentityTrackingConfig,
    team_of_jersey: dict[str, str],
    listed: dict[str, set[str]],
) -> dict[str, set[str]]:
    """Clear numbers outside the list (and not compatible with it) read
    ``new_players.min_readings`` times, per team: candidates for new players."""
    from basketvision.players.numbers import compatible

    votes: Counter[Identity] = Counter()
    for read in reads:
        if not is_clear(read, config.clear_reading) or read.text is None:
            continue
        team_id = team_of_jersey.get(read.jersey)
        if team_id is None or any(
            compatible(read.text, n) for n in listed.get(team_id, set())
        ):
            continue
        votes[(team_id, read.text)] += 1
    added: dict[str, set[str]] = {}
    for (team_id, number), count in votes.items():
        if count >= config.new_players.min_readings:
            added.setdefault(team_id, set()).add(number)
    return added
