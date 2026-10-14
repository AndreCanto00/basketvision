from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from basketvision.players.identity import (
    Fragment,
    FragmentReading,
    hellinger,
    kmeans,
    load_player_identity_config,
    nearest_cluster,
    propose_player_list,
)

CONFIG = load_player_identity_config(
    Path(__file__).parents[2] / "configs" / "player_identity.yaml"
)


def test_hellinger_distance_matches_bhattacharyya_order() -> None:
    a = np.array([1.0, 0, 0, 0])
    b = np.array([0.5, 0.5, 0, 0])
    c = np.array([0, 0, 0, 1.0])
    assert np.linalg.norm(hellinger(a) - hellinger(b)) < np.linalg.norm(
        hellinger(a) - hellinger(c)
    )
    assert np.allclose(hellinger(np.array([2.0, 2.0])), [np.sqrt(0.5)] * 2)


def test_kmeans_is_deterministic_and_separates_groups() -> None:
    rng = np.random.default_rng(1)
    points = np.vstack(
        [rng.normal(centre, 0.05, size=(20, 2)) for centre in ((0, 0), (1, 0), (0, 1))]
    )
    centres, labels = kmeans(points, 3, seed=0, iterations=50)
    again, labels_again = kmeans(points, 3, seed=0, iterations=50)
    assert np.array_equal(labels, labels_again) and np.allclose(centres, again)
    assert {len(set(labels[i : i + 20])) for i in (0, 20, 40)} == {1}
    assert len(set(labels)) == 3
    with pytest.raises(ValueError):
        kmeans(points[:2], 3, seed=0, iterations=5)


def test_nearest_cluster_refuses_ambiguous_vectors() -> None:
    centres = np.array([[0.0, 0.0], [1.0, 0.0]])
    assert nearest_cluster(np.array([0.1, 0.0]), centres, 0.8) == 0
    assert nearest_cluster(np.array([0.5, 0.0]), centres, 0.8) is None


def _fragment(
    track_id: int, texts: list[str], start: float = 1.0, jersey: str = "light"
) -> Fragment:
    return Fragment(
        track_id=track_id,
        start_sec=start,
        end_sec=start + 2,
        points=60,
        majority_class="player",
        histogram=None,
        readings=[
            FragmentReading(i, start + i / 30, (0, 0, 10, 20), 0.9, t, 0.9, jersey)
            for i, t in enumerate(texts)
        ],
    )


def test_player_list_proposal_counts_fragments_and_readings() -> None:
    referee = _fragment(6, ["9"] * 9, jersey="dark")
    referee.majority_class = "referee"
    mixed = _fragment(7, ["0"] * 4)  # a white player's number seen in a...
    mixed.readings += _fragment(7, ["34"] * 3, jersey="dark").readings  # ...navy one
    fragments = [
        _fragment(1, ["22", "22", "2", "22"], jersey="dark"),
        _fragment(2, ["22", "22", "22"], jersey="dark"),
        _fragment(3, ["7", "1"], jersey="dark"),  # noise: no vote
        _fragment(4, ["4"] * 8, jersey="dark"),  # one fragment, many readings
        _fragment(5, ["6"] * 5, start=40.0),  # outside the enrolment span
        referee,  # referees are not players
        mixed,
    ]
    proposal = propose_player_list(fragments, CONFIG)
    dark = {r["number"]: r for r in proposal["dark"]}
    assert dark["22"]["fragments"] == 2 and dark["22"]["proposed"]
    assert dark["22"]["fragment_ids"] == [1, 2]
    assert not dark["7"]["proposed"] and dark["7"]["readings"] == 1
    assert (dark["4"]["fragments"], dark["4"]["proposed"]) == (1, True)
    assert "9" not in dark and dark["34"]["fragment_ids"] == [7]
    # Readings count for the jersey of their own number box.
    assert [r["number"] for r in proposal["light"]] == ["0"]
