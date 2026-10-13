from __future__ import annotations

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from basketvision.utils.files import sha256_file

APP = Path(__file__).parents[2] / "apps" / "review_app.py"


@pytest.fixture
def project(tmp_path: Path, monkeypatch) -> dict[str, Path]:
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "unit"))
    from test_reviews import write_events

    events = write_events(tmp_path / "events.json")
    reviews = tmp_path / "reviewed_events.json"
    monkeypatch.setenv("BASKETVISION_EVENTS_PATH", str(events))
    monkeypatch.setenv("BASKETVISION_REVIEWS_PATH", str(reviews))
    monkeypatch.setenv("BASKETVISION_CLIPS_DIR", str(tmp_path / "no_clips"))
    monkeypatch.setenv("BASKETVISION_DEBUG_DIR", str(tmp_path / "no_debug"))
    return {"events": events, "reviews": reviews}


def test_review_app_saves_corrections_without_touching_predictions(
    project: dict[str, Path],
) -> None:
    before = sha256_file(project["events"])
    app = AppTest.from_file(str(APP), default_timeout=30).run()

    assert not app.exception
    assert app.title[0].value == "BasketVision — Revisione eventi"
    assert [m.value for m in app.metric] == ["2", "0", "0"]
    assert any("Da rivedere" in w.value for w in app.warning) is False  # ev_0001 first

    app.selectbox[0].select("ev_0002").run()
    assert any("Da rivedere: why" in w.value for w in app.warning)
    app.radio[0].set_value("missed")
    app.text_area[0].set_value("ball bounced out")
    app.button[0].click().run()  # "Salva revisione"

    assert not app.exception
    saved = json.loads(project["reviews"].read_text())
    (review,) = saved["reviews"]
    assert review["event_id"] == "ev_0002" and review["reviewed_status"] == "missed"
    assert review["original_status"] == "uncertain" and review["anchor_sec"] is None
    assert saved["events_sha256"] == before
    assert sha256_file(project["events"]) == before
    assert [m.value for m in app.metric] == ["2", "1", "0"]


def test_review_app_adds_a_missing_shot(project: dict[str, Path]) -> None:
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    add_form_time = next(
        n for n in app.number_input if n.label == "Tempo (s, sorgente)"
    )
    add_form_time.set_value(70.0)
    next(b for b in app.button if b.label == "Aggiungi").click().run()

    assert not app.exception
    (review,) = json.loads(project["reviews"].read_text())["reviews"]
    assert review["added_id"] == "add_0001" and review["anchor_sec"] == 70.0
    assert review["reviewed_status"] == "made"
    assert [m.value for m in app.metric] == ["2", "0", "1"]


def test_review_app_refuses_reviews_of_changed_predictions(
    project: dict[str, Path],
) -> None:
    project["reviews"].write_text(
        json.dumps(
            {
                "events_path": "x",
                "events_sha256": "0" * 64,
                "events_run_id": "run_x",
                "reviews": [],
            }
        )
    )
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert any("SHA-256" in e.value for e in app.error)
