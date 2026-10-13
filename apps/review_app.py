"""Local Streamlit UI to review predicted events (TASK 019).

Lists the events of an ``events.json``, jumps to them in the source video, the
event clip and the debug video, and records corrections and missing shots in
a separate ``reviewed_events.json``. The predictions are never modified.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import streamlit as st

from basketvision.review.reviews import (
    Review,
    ReviewedStatus,
    ReviewStorageError,
    effective_events,
    load_events,
    load_reviews,
    next_added_id,
    now_utc,
    remove_review,
    save_reviews,
    upsert_review,
)
from basketvision.utils.files import sha256_file

DEFAULT_EVENTS = "artifacts/runs/task_015_events/events.json"
DEFAULT_CLIPS = "artifacts/exports/task_017_clips"
DEFAULT_DEBUG = "artifacts/exports/task_019_debug"

STATUS_LABELS = {
    ReviewedStatus.MADE.value: "Canestro (made)",
    ReviewedStatus.MISSED.value: "Tiro sbagliato (missed)",
    ReviewedStatus.UNCERTAIN.value: "Incerto (uncertain)",
    ReviewedStatus.NOT_A_SHOT.value: "Non è un tiro (not_a_shot)",
}
ORIGIN_LABELS = {
    "prediction": "predizione",
    "corrected": "corretto",
    "added": "aggiunto",
}


def _paths() -> dict[str, Path]:
    events = Path(os.environ.get("BASKETVISION_EVENTS_PATH", DEFAULT_EVENTS))
    reviews = Path(
        os.environ.get(
            "BASKETVISION_REVIEWS_PATH", str(events.parent / "reviewed_events.json")
        )
    )
    return {
        "events": events,
        "reviews": reviews,
        "clips": Path(os.environ.get("BASKETVISION_CLIPS_DIR", DEFAULT_CLIPS)),
        "debug": Path(os.environ.get("BASKETVISION_DEBUG_DIR", DEFAULT_DEBUG)),
    }


def _manifest(directory: Path, name: str, events_sha: str) -> dict | None:
    """A clips/debug manifest only if it was built from this events.json."""
    path = directory / name
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if data.get("events_sha256") == events_sha else None


def _fmt(seconds: float | None) -> str:
    if seconds is None:
        return "–"
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes):02d}:{rest:06.3f}"


def main() -> None:
    st.set_page_config(page_title="BasketVision — revisione eventi", layout="wide")
    st.title("BasketVision — Revisione eventi")
    paths = _paths()
    try:
        events = load_events(paths["events"])
        reviews = load_reviews(paths["reviews"], paths["events"])
    except ReviewStorageError as exc:
        st.error(str(exc))
        st.stop()
    events_sha = sha256_file(paths["events"])
    clips = _manifest(paths["clips"], "clips_manifest.json", events_sha)
    debug = _manifest(paths["debug"], "debug_manifest.json", events_sha)

    with st.sidebar:
        reviewer = st.text_input("Revisore", value="user")
        statuses = st.multiselect(
            "Stati da mostrare",
            options=list(STATUS_LABELS),
            default=list(STATUS_LABELS),
            format_func=STATUS_LABELS.get,
        )
        st.caption(
            f"Predizioni: `{paths['events']}` (run `{events.run.id}`, "
            f"SHA-256 {events_sha[:12]}…) — mai modificate."
        )
        st.caption(f"Revisioni: `{paths['reviews']}`")

    rows = [r for r in effective_events(events, reviews) if r["status"] in statuses]
    st.subheader("Eventi")
    st.dataframe(
        [
            {
                "ID": r["key"],
                "Stato": r["status"],
                "Predetto": r["predicted_status"] or "–",
                "Tempo": _fmt(r["anchor_sec"]),
                "Origine": ORIGIN_LABELS[r["origin"]],
                "Nota": r["note"],
            }
            for r in rows
        ],
        hide_index=True,
        width="stretch",
    )
    metric_cols = st.columns(3)
    metric_cols[0].metric("Eventi predetti", len(events.events))
    metric_cols[1].metric(
        "Corretti", sum(1 for r in reviews.reviews if r.event_id is not None)
    )
    metric_cols[2].metric(
        "Aggiunti", sum(1 for r in reviews.reviews if r.added_id is not None)
    )

    by_id = {e.id: e for e in events.events}
    choices = [r["key"] for r in rows]
    if choices:
        selected = st.selectbox("Evento da esaminare", choices)
        row = next(r for r in rows if r["key"] == selected)
        event = by_id.get(selected)
        if event is not None:
            st.markdown(
                f"**{event.id}** — predetto **{event.status.value}**"
                + (
                    f", punteggio {event.event_score:.2f}"
                    if event.event_score is not None
                    else ""
                )
                + f" · ancora {_fmt(event.anchor_sec)} ({event.anchor_type.value})"
                + f" · motivi: {', '.join(event.reasons)}"
            )
            if event.review_reason:
                st.warning(f"Da rivedere: {event.review_reason}")
            video_cols = st.columns(2)
            clip = next(
                (
                    c
                    for c in (clips or {}).get("clips", [])
                    if c["event_id"] == event.id
                ),
                None,
            )
            with video_cols[0]:
                st.caption("Clip dell'evento")
                if clip is not None and (paths["clips"] / clip["path"]).is_file():
                    st.video(str(paths["clips"] / clip["path"]))
                else:
                    source = Path(events.source_video.path)
                    if source.is_file():
                        st.video(str(source), start_time=int(event.clip.start_sec))
                    st.caption("(clip non esportata: video sorgente dall'inizio clip)")
            with video_cols[1]:
                st.caption("Video di debug (decisioni delle fasi)")
                video = next(
                    (
                        v
                        for v in (debug or {}).get("videos", [])
                        if v["segment"]["id"] == event.segment_id
                    ),
                    None,
                )
                if video is not None and (paths["debug"] / video["path"]).is_file():
                    # The debug video runs at a nominal frame rate: start 1 s
                    # early so the clip window is never skipped.
                    offset = max(
                        0.0,
                        event.clip.start_sec - video["first_frame_source_sec"] - 1.0,
                    )
                    st.video(
                        str(paths["debug"] / video["path"]), start_time=int(offset)
                    )
                else:
                    st.info("Video di debug non disponibile per questo run.")

        st.subheader("Correzione")
        existing = next((r for r in reviews.reviews if r.key == selected), None)
        with st.form("review"):
            status = st.radio(
                "Stato corretto",
                options=list(STATUS_LABELS),
                index=list(STATUS_LABELS).index(row["status"]),
                format_func=STATUS_LABELS.get,
                horizontal=True,
            )
            anchor = st.number_input(
                "Tempo dell'evento (s, sorgente)",
                min_value=0.0,
                max_value=float(events.source_video.duration_sec),
                value=float(row["anchor_sec"]),
                step=0.1,
                format="%.3f",
            )
            note = st.text_area("Nota", value=existing.note if existing else "")
            saved = st.form_submit_button("Salva revisione")
        if saved:
            predicted = event.anchor_sec if event is not None else None
            review = Review(
                event_id=selected if event is not None else None,
                added_id=None if event is not None else selected,
                original_status=event.status.value if event is not None else None,
                reviewed_status=ReviewedStatus(status),
                anchor_sec=None
                if predicted is not None and abs(anchor - predicted) < 1e-6
                else anchor,
                note=note,
                reviewer=reviewer or "user",
                reviewed_at_utc=now_utc(),
            )
            save_reviews(upsert_review(reviews, review), paths["reviews"])
            st.success(f"Revisione di {selected} salvata in {paths['reviews']}.")
            st.rerun()
        if existing is not None and st.button("Elimina questa revisione"):
            save_reviews(remove_review(reviews, selected), paths["reviews"])
            st.rerun()
    else:
        st.info("Nessun evento con gli stati selezionati.")

    st.subheader("Aggiungi un tiro mancante")
    with st.form("add"):
        added_status = st.radio(
            "Stato",
            options=[s for s in STATUS_LABELS if s != ReviewedStatus.NOT_A_SHOT.value],
            format_func=STATUS_LABELS.get,
            horizontal=True,
        )
        added_time = st.number_input(
            "Tempo (s, sorgente)",
            min_value=0.0,
            max_value=float(events.source_video.duration_sec),
            value=0.0,
            step=0.1,
            format="%.3f",
        )
        added_note = st.text_area("Nota", key="added_note")
        added = st.form_submit_button("Aggiungi")
    if added:
        review = Review(
            added_id=next_added_id(reviews),
            reviewed_status=ReviewedStatus(added_status),
            anchor_sec=added_time,
            note=added_note,
            reviewer=reviewer or "user",
            reviewed_at_utc=now_utc(),
        )
        save_reviews(upsert_review(reviews, review), paths["reviews"])
        st.success(f"Aggiunto {review.added_id}.")
        st.rerun()


main()
