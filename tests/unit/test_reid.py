from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from basketvision.config import ConfigError, load_models_config
from basketvision.players.identity_track_run import (
    IdentityTrackingError,
    run_identity_tracking,
)
from basketvision.players.identity_tracker import (
    IdentityTracker,
    load_identity_tracking_config,
)
from basketvision.players.reid import (
    ReidEncoder,
    gated_distance,
    join_appearance,
    reid_distance,
)
from basketvision.players.tracking import load_player_tracking_config

REPO = Path(__file__).parents[2]
CONFIG = load_identity_tracking_config(REPO / "configs" / "identity_tracking.yaml")
TRACKING = load_player_tracking_config(REPO / "configs" / "player_tracking.yaml")
BINS = 128


def _colour(index: int) -> np.ndarray:
    histogram = np.zeros(BINS, dtype=np.float32)
    histogram[index] = 1.0
    return histogram


WHITE, NAVY = _colour(0), _colour(1)
ANNA, BEA = np.array([1.0, 0.0]), np.array([-1.0, 0.0])


def test_repository_encoder_is_pinned_and_known() -> None:
    models = load_models_config(REPO / "configs" / "models.yaml")
    assert CONFIG.reid is not None
    entry = models.encoder(CONFIG.reid.encoder)
    assert entry.approved and entry.weights.sha256
    assert entry.weights.url.startswith("https://")
    with pytest.raises(ConfigError, match="Encoder 'missing'"):
        models.encoder("missing")


def test_reid_distance_range() -> None:
    assert reid_distance(ANNA, ANNA) == pytest.approx(0, abs=1e-6)
    assert reid_distance(ANNA, BEA) == pytest.approx(1)


def test_colour_blocks_the_other_team_and_reid_a_teammate() -> None:
    def distance(a, b):
        return gated_distance(a, b, BINS, 0.5, 0.35)

    white_anna = join_appearance(WHITE, ANNA, BINS)
    assert distance(white_anna, white_anna) == pytest.approx(0)
    assert distance(white_anna, join_appearance(NAVY, ANNA, BINS)) is None
    assert distance(white_anna, join_appearance(WHITE, BEA, BINS)) is None
    assert join_appearance(None, ANNA, BINS).dtype == np.float32
    # No histogram (box too small): only the embedding decides.
    assert distance(white_anna, join_appearance(None, ANNA, BINS)) == pytest.approx(0)


def _track_swap(reid: bool) -> list[set[int]]:
    """Two teammates stand side by side, vanish, and return with their places
    exchanged. Returns, per track, the people (0, 1) it followed."""
    config = CONFIG if reid else CONFIG.model_copy(update={"reid": None})
    tracker = IdentityTracker(TRACKING.appearance, config)
    left, right = np.array([0.0, 0, 50, 100]), np.array([30.0, 0, 80, 100])
    order = []
    for frame in range(20):
        if 8 <= frame < 12:
            boxes, people = [], []
        else:
            boxes, people = [left, right], [0, 1] if frame < 8 else [1, 0]
        order.append(people)
        looks = [
            join_appearance(WHITE, (ANNA, BEA)[p], BINS) if reid else WHITE
            for p in people
        ]
        none = [None] * len(boxes)
        tracker.update_with_identities(boxes, [0.9] * len(boxes), looks, none, none)
    return [{order[f][d] for f, d in t.detections} for t in tracker.results()]


def test_reid_keeps_teammates_apart_where_colour_swaps_them() -> None:
    assert _track_swap(reid=False) == [{0, 1}, {0, 1}]
    assert _track_swap(reid=True) == [{0}, {1}]


def test_encoder_gets_bgr_and_returns_unit_rows() -> None:
    class Model:
        def extract_embeddings(self, detections, frame, batch_size):
            self.pixel = frame[0, 0].tolist()
            return np.full((len(detections), 4), 3.0, dtype=np.float32)

    model = Model()
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    frame[..., 0] = 200  # red in RGB
    rows = ReidEncoder(model).embed(frame, [[0, 0, 5, 5], [1, 1, 6, 6]])
    assert model.pixel == [0, 0, 200]
    assert rows.shape == (2, 4)
    assert np.linalg.norm(rows, axis=1) == pytest.approx([1, 1])


def test_features_without_embeddings_are_refused(tmp_path: Path, monkeypatch) -> None:
    import basketvision.players.identity_track_run as run

    video = {"id": "v", "path": "v.mp4", "duration_sec": 1.0}
    monkeypatch.setattr(run, "inspect_video", lambda _: {"source_video": video})
    (tmp_path / "features.json").write_text(
        json.dumps({"inputs": {"source_video": video}, "config": {}, "frames": []})
    )
    np.save(tmp_path / "appearances.npy", np.zeros((0, BINS)))
    monkeypatch.chdir(REPO)
    with pytest.raises(IdentityTrackingError, match="run identity-features again"):
        run_identity_tracking(
            "configs/identity_tracking.yaml", tmp_path, tmp_path, tmp_path / "p.json",
            "v.mp4", tmp_path / "out",
        )  # fmt: skip
