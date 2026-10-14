"""Player identity from jersey colour and number (TASK 027, D038, D039).

Track fragments (TASK 026 tracker on every frame) are the unit. Each
fragment has a mean torso colour histogram and the readings of the number
boxes inside its boxes. Identity = team + jersey number:

1. **Teams:** fragments whose detector class majority is ``referee`` are
   referees; the others are clustered by K-means (k = 2) on the fragments of
   the enrolment span, in Hellinger space (square root of the histograms);
   every fragment then takes its nearest cluster, or no team when the two
   clusters are about equally near. Which cluster is which team is
   confirmed by the user.
2. **Player list:** every number reading carries the jersey of its own
   number box (light / dark by brightness, D039), so a reading of a
   neighbour inside a mixed fragment counts for the neighbour's jersey. In
   the enrolment span, each fragment's readings of one jersey are resolved
   in the open set (``players.numbers.resolve``); the numbers found per
   jersey are proposed to the user, who confirms the list.
3. **Identity** (later step): readings resolved in the closed set of the
   fragment's team; a fragment holding two confirmed numbers is cut;
   fragments with the same identity are one player.

Pure functions; ``identity_run`` does the video I/O.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import Field, ValidationError

from basketvision.config import ConfigError, StrictConfig
from basketvision.players.appearance import TorsoRegion
from basketvision.players.numbers import compatible, resolve


class EnrolmentConfig(StrictConfig):
    start_sec: float = Field(ge=0)
    end_sec: float = Field(gt=0)
    # Numbers proposed for the list need this many fragments voting them,
    # or this many readings in all.
    min_fragments: int = Field(ge=1)
    min_readings: int = Field(ge=1)


class TeamClusteringConfig(StrictConfig):
    clusters: int = Field(ge=2)
    min_fragment_points: int = Field(ge=1)
    seed: int = 0
    iterations: int = Field(ge=1)
    # A fragment gets no team when (nearest distance / second nearest) is
    # above this ratio.
    max_distance_ratio: float = Field(gt=0, le=1)


class FragmentReadingConfig(StrictConfig):
    min_player_ios: float = Field(gt=0, le=1)
    min_detection_confidence: float = Field(ge=0, le=1)
    min_ocr_confidence: float = Field(ge=0, le=1)
    variant: Literal["gray", "gray_or_inverted", "jersey_colour"]
    min_support: int = Field(ge=1)
    max_contradiction_share: float = Field(ge=0, lt=1)


class PlayerIdentityConfig(StrictConfig):
    schema_version: Literal["1.0"] = "1.0"
    number_reading_config: Path
    torso: TorsoRegion = TorsoRegion()
    bins: tuple[int, int, int] = (8, 4, 4)
    teams: TeamClusteringConfig
    readings: FragmentReadingConfig
    enrolment: EnrolmentConfig
    identity: IdentityConfig


def load_player_identity_config(path: str | Path) -> PlayerIdentityConfig:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return PlayerIdentityConfig.model_validate(payload)
    except OSError as exc:
        raise ConfigError(f"Unable to read '{config_path}': {exc}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(
            f"Invalid player identity config '{config_path}': {exc}"
        ) from exc


# --- teams ----------------------------------------------------------------------


def hellinger(histogram: np.ndarray) -> np.ndarray:
    """Square root of an L1-normalized histogram: Euclidean distances between
    these vectors are Hellinger distances of the histograms."""
    total = float(histogram.sum())
    return np.sqrt(histogram / total) if total > 0 else histogram


def kmeans(
    points: np.ndarray, k: int, *, seed: int, iterations: int
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic k-means++ (seeded); returns (centroids, labels)."""
    if len(points) < k:
        raise ValueError(f"need at least {k} points for {k} clusters")
    rng = np.random.default_rng(seed)
    centroids = [points[rng.integers(len(points))]]
    for _ in range(1, k):
        nearest = np.min([np.sum((points - c) ** 2, axis=1) for c in centroids], axis=0)
        total = float(nearest.sum())
        probabilities = nearest / total if total > 0 else None
        centroids.append(points[rng.choice(len(points), p=probabilities)])
    centres = np.array(centroids)
    labels = np.zeros(len(points), dtype=int)
    for _ in range(iterations):
        distances = np.linalg.norm(points[:, None, :] - centres[None], axis=2)
        new_labels = distances.argmin(axis=1)
        if _ > 0 and np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for index in range(k):
            members = points[labels == index]
            if len(members):
                centres[index] = members.mean(axis=0)
    return centres, labels


def nearest_cluster(
    vector: np.ndarray, centroids: np.ndarray, max_distance_ratio: float
) -> int | None:
    distances = np.linalg.norm(centroids - vector, axis=1)
    order = np.argsort(distances)
    first, second = distances[order[0]], distances[order[1]]
    if second > 0 and first / second > max_distance_ratio:
        return None
    return int(order[0])


# --- readings -------------------------------------------------------------------


@dataclass
class FragmentReading:
    decode_index: int
    source_time_sec: float
    box: tuple[int, int, int, int]
    detection_confidence: float
    text: str | None
    ocr_confidence: float
    jersey: str = "light"  # of the number box (players.numbers.jersey_of)


@dataclass
class Fragment:
    track_id: int
    start_sec: float
    end_sec: float
    points: int
    majority_class: str
    histogram: np.ndarray | None
    readings: list[FragmentReading] = field(default_factory=list)

    def texts(self, min_ocr_confidence: float, jersey: str | None = None) -> list[str]:
        return [
            r.text
            for r in self.readings
            if r.text is not None
            and r.ocr_confidence >= min_ocr_confidence
            and (jersey is None or r.jersey == jersey)
        ]


def fragment_number(
    fragment: Fragment,
    config: FragmentReadingConfig,
    allowed: set[str] | None,
    jersey: str | None = None,
) -> str | None:
    return resolve(
        fragment.texts(config.min_ocr_confidence, jersey),
        allowed,
        config.min_support,
        config.max_contradiction_share,
    )


def in_span(fragment: Fragment, start_sec: float, end_sec: float) -> bool:
    return fragment.start_sec < end_sec and fragment.end_sec >= start_sec


def propose_player_list(
    fragments: list[Fragment], config: PlayerIdentityConfig
) -> dict[str, list[dict[str, Any]]]:
    """Per jersey, the numbers read in the enrolment span, most supported
    first, each flagged ``proposed`` when it meets the enrolment thresholds."""
    enrolment = config.enrolment
    votes: dict[str, Counter[str]] = {}
    readings: dict[str, Counter[str]] = {}
    evidence: dict[tuple[str, str], list[int]] = {}
    for fragment in fragments:
        if fragment.majority_class == "referee" or not in_span(
            fragment, enrolment.start_sec, enrolment.end_sec
        ):
            continue
        for jersey in sorted({r.jersey for r in fragment.readings}):
            texts = [
                t
                for r in fragment.readings
                if r.jersey == jersey
                and enrolment.start_sec <= r.source_time_sec < enrolment.end_sec
                and (t := r.text) is not None
                and r.ocr_confidence >= config.readings.min_ocr_confidence
            ]
            readings.setdefault(jersey, Counter()).update(texts)
            number = resolve(
                texts,
                None,
                config.readings.min_support,
                config.readings.max_contradiction_share,
            )
            if number is not None:
                votes.setdefault(jersey, Counter())[number] += 1
                evidence.setdefault((jersey, number), []).append(fragment.track_id)
    proposal: dict[str, list[dict[str, Any]]] = {}
    for jersey in sorted(set(votes) | set(readings)):
        numbers = set(votes.get(jersey, {})) | set(readings.get(jersey, {}))
        rows = [
            {
                "number": number,
                "fragments": votes.get(jersey, Counter())[number],
                "readings": readings.get(jersey, Counter())[number],
                "fragment_ids": evidence.get((jersey, number), []),
            }
            for number in numbers
        ]
        rows.sort(key=lambda r: (-r["fragments"], -r["readings"], r["number"]))
        for row in rows:
            row["proposed"] = (
                row["fragments"] >= enrolment.min_fragments
                or row["readings"] >= enrolment.min_readings
            )
        proposal[jersey] = rows
    return proposal


# --- identity -------------------------------------------------------------------


class NewPlayersConfig(StrictConfig):
    # A number outside the list (and not one digit of a listed number) is
    # added to a team when this many fragments vote it (open set).
    min_fragments: int = Field(ge=1)


class IdentityConfig(StrictConfig):
    # The jersey of a fragment's readings decides its team when at least
    # min_support readings exist and this share agree; else the colour
    # cluster decides.
    jersey_min_share: float = Field(gt=0.5, le=1)
    new_players: NewPlayersConfig
    # Two segments with the same identity overlapping longer than this are
    # a conflict: the less supported one loses its number.
    max_same_identity_overlap_sec: float = Field(ge=0)
    # ...unless their boxes overlap at least this much (one player, two
    # fragments).
    same_place_min_iou: float = Field(gt=0, le=1)


@dataclass
class Segment:
    track_id: int
    start_sec: float
    end_sec: float
    team_id: str | None  # roster team ID, "referee", or None
    number: str | None
    support: int  # readings resolving to the number
    readings: int  # readings of the team's jersey in the segment
    status: str  # identified / no_number / conflict / referee / no_team

    @property
    def label(self) -> str | None:
        if self.team_id is None:
            return None
        if self.team_id == "referee":
            return "referee"
        return f"{self.team_id}#{self.number or '?'}"


def fragment_team(
    fragment: Fragment,
    cluster_team: str | None,
    team_of_jersey: dict[str, str],
    config: PlayerIdentityConfig,
    identity: IdentityConfig,
) -> str | None:
    if fragment.majority_class == "referee":
        return "referee"
    jerseys = Counter(
        r.jersey
        for r in fragment.readings
        if r.text is not None and r.ocr_confidence >= config.readings.min_ocr_confidence
    )
    total = sum(jerseys.values())
    if total >= config.readings.min_support:
        jersey, count = jerseys.most_common(1)[0]
        if count / total >= identity.jersey_min_share and jersey in team_of_jersey:
            return team_of_jersey[jersey]
    return cluster_team


def new_numbers(
    fragments: list[Fragment],
    listed: dict[str, set[str]],
    team_of_jersey: dict[str, str],
    config: PlayerIdentityConfig,
    identity: IdentityConfig,
) -> dict[str, set[str]]:
    """Numbers outside the list voted by enough fragments, per team."""
    votes: dict[str, Counter[str]] = {}
    for fragment in fragments:
        if fragment.majority_class == "referee":
            continue
        for jersey, team_id in team_of_jersey.items():
            number = fragment_number(fragment, config.readings, None, jersey)
            if number is None or any(
                compatible(number, n) for n in listed.get(team_id, set())
            ):
                continue
            votes.setdefault(team_id, Counter())[number] += 1
    return {
        team_id: {
            n for n, c in counter.items() if c >= identity.new_players.min_fragments
        }
        for team_id, counter in votes.items()
    }


def segment_fragment(
    fragment: Fragment,
    team_id: str | None,
    allowed: set[str],
    jersey: str | None,
    config: PlayerIdentityConfig,
) -> list[Segment]:
    """Cut a fragment where two confirmed numbers alternate; resolve each part."""
    rc = config.readings
    if team_id is None or team_id == "referee":
        status = "referee" if team_id == "referee" else "no_team"
        return [
            Segment(
                fragment.track_id, fragment.start_sec, fragment.end_sec, team_id,
                None, 0, 0, status,
            )
        ]  # fmt: skip
    resolved = [
        (r.source_time_sec, resolve([r.text], allowed, 1, 0.0))
        for r in fragment.readings
        if r.text is not None
        and r.ocr_confidence >= rc.min_ocr_confidence
        and (jersey is None or r.jersey == jersey)
    ]
    counts = Counter(n for _, n in resolved if n is not None)
    confirmed = {n for n, c in counts.items() if c >= rc.min_support}
    cuts = []
    if len(confirmed) > 1:
        sequence = [(t, n) for t, n in resolved if n in confirmed]
        cuts = [(a[0] + b[0]) / 2 for a, b in pairwise(sequence) if a[1] != b[1]]
    bounds = [fragment.start_sec, *cuts, fragment.end_sec]
    segments = []
    for start, end in pairwise(bounds):
        last = end == fragment.end_sec
        texts = [
            n if n is not None else "-"
            for t, n in resolved
            if start <= t < end or (last and t == end)
        ]
        number = resolve(
            [t for t in texts if t != "-"] + [t for t in texts if t == "-"],
            allowed | {"-"},
            rc.min_support,
            rc.max_contradiction_share,
        )
        number = None if number == "-" else number
        segments.append(
            Segment(
                fragment.track_id, start, end, team_id, number,
                sum(t == number for t in texts) if number else 0, len(texts),
                "identified" if number else "no_number",
            )
        )  # fmt: skip
    return segments


def resolve_conflicts(
    segments: list[Segment],
    identity: IdentityConfig,
    same_place: Callable[[Segment, Segment], bool] = lambda a, b: False,
) -> None:
    """One player cannot be in two places: of two overlapping segments with
    the same identity, the less supported one loses its number, unless both
    follow the same person (``same_place``: two fragments on one player)."""
    by_identity: dict[tuple[str, str], list[Segment]] = {}
    for segment in segments:
        if segment.number is not None and segment.team_id is not None:
            by_identity.setdefault((segment.team_id, segment.number), []).append(
                segment
            )
    for group in by_identity.values():
        group.sort(key=lambda s: (-s.support, s.start_sec))
        kept: list[Segment] = []
        for segment in group:
            clash = any(
                min(segment.end_sec, k.end_sec) - max(segment.start_sec, k.start_sec)
                > identity.max_same_identity_overlap_sec
                and not same_place(segment, k)
                for k in kept
            )
            if clash:
                segment.number, segment.status = None, "conflict"
            else:
                kept.append(segment)


PlayerIdentityConfig.model_rebuild()
