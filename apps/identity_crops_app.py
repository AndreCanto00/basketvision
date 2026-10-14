"""Streamlit review of the identity crop labels (TASK 027, D038).

Shows the ≈ 300 player and referee crops of the test span (30-175 s),
pre-filled with Claude's draft (by eye, before the identity method ran).
Each crop gets the identity of its main person as seen in the crop: the team
letter and the jersey number (``a6``, ``b22``), the team letter and ``?``
when the number is not visible (``a?``), ``r`` referee, ``o`` other person,
``x`` not evaluable. Team letters are the last part of the roster team IDs
(``team_a`` → ``a``). Saving a page writes the shown values as the human
labels of those crops (reviewed); the draft fields are never overwritten.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path

import streamlit as st
from pydantic import ValidationError

from basketvision.annotation.identity_labels import load_identity_crops
from basketvision.annotation.roster import RosterStorageError, load_roster
from basketvision.annotation.storage import (
    SegmentStorageError,
    source_from_video_report,
)
from basketvision.annotation.teams import (
    LabelsReview,
    TeamLabelStorageError,
    review_crops,
    save_atomic,
    set_review,
)

DEFAULT_REPORT = "artifacts/runs/task_002_probe/video_report.json"
DEFAULT_ROSTER = "data/annotations/roster.json"
DEFAULT_CROPS = "data/annotations/identity_crop_labels.json"
PAGE_SIZE = 30
COLUMNS = 6
SHORTHAND = {"r": "referee", "o": "other", "x": "not_evaluable"}


def team_letters(team_ids: list[str]) -> dict[str, str]:
    """``team_a`` → ``a``: the part after the last underscore, lower case."""
    letters = {t.rsplit("_", 1)[-1].lower(): t for t in team_ids}
    if len(letters) != len(team_ids):
        raise ValueError("roster team IDs do not give distinct letters")
    return letters


def to_label(text: str, letters: dict[str, str]) -> str:
    """``a6``, ``b?``, ``r``, ``o`` or ``x`` typed by the reviewer, as a label."""
    value = text.strip().lower().replace(" ", "")
    if value in SHORTHAND:
        return SHORTHAND[value]
    match = re.fullmatch(r"([a-z0-9]+?)([0-9]{1,2}|\?)", value)
    if match and match.group(1) in letters:
        return f"{letters[match.group(1)]}#{match.group(2)}"
    raise ValueError(
        f"'{text}': scrivi squadra+numero (a6, b22), squadra+? (a?), r, o o x"
    )


def to_text(label: str | None, letters: dict[str, str]) -> str:
    if label is None:
        return ""
    inverse = {v: k for k, v in SHORTHAND.items()}
    if label in inverse:
        return inverse[label]
    team_id, number = label.split("#", 1)
    letter = next(k for k, v in letters.items() if v == team_id)
    return f"{letter}{number}"


def main() -> None:
    st.set_page_config(page_title="BasketVision — Identità dei crop", layout="wide")
    st.title("BasketVision — Identità dei giocatori nei crop (30–175 s)")
    report_path = Path(os.getenv("BASKETVISION_VIDEO_REPORT", DEFAULT_REPORT))
    roster_path = Path(os.getenv("BASKETVISION_ROSTER_PATH", DEFAULT_ROSTER))
    crops_path = Path(os.getenv("BASKETVISION_IDENTITY_CROPS_PATH", DEFAULT_CROPS))
    try:
        source = source_from_video_report(report_path)
        roster = load_roster(roster_path, source)
        letters = team_letters([t.team_id for t in roster.teams])
        manifest = load_identity_crops(crops_path, source)
    except (
        SegmentStorageError,
        RosterStorageError,
        TeamLabelStorageError,
        ValueError,
    ) as exc:
        st.error(str(exc))
        st.stop()
    st.caption(
        "TASK 027 · la persona principale del riquadro, come si vede nel crop: "
        + ", ".join(
            f"`{k}` = {roster.team(v).name} ({roster.team(v).jersey_colors})"
            for k, v in sorted(letters.items())
        )
        + ". Scrivi squadra+numero (`a6`, `b22`), squadra+`?` se il numero non "
        "si vede (`a?`), `r` arbitro, `o` altra persona, `x` non valutabile. "
        "I valori precompilati sono bozze di Claude (a occhio)."
    )

    reviewed = sum(crop.reviewed for crop in manifest.crops)
    columns = st.columns(3)
    columns[0].metric("Crop", len(manifest.crops))
    columns[1].metric("Revisionati", f"{reviewed}/{len(manifest.crops)}")
    columns[2].metric("Revisione completa", "sì" if manifest.is_complete else "no")
    counts = Counter(crop.label for crop in manifest.crops if crop.reviewed)
    if counts:
        st.caption(
            "Etichette revisionate: "
            + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
        )

    view = st.radio(
        "Mostra", ["Da revisionare", "Tutti"], horizontal=True, key="identity_view"
    )
    shown = [c for c in manifest.crops if view == "Tutti" or not c.reviewed]
    if not shown:
        st.success("Tutti i crop sono revisionati.")
    else:
        pages = (len(shown) + PAGE_SIZE - 1) // PAGE_SIZE
        page = st.number_input(
            f"Pagina (1–{pages})", min_value=1, max_value=pages, value=1, step=1
        )
        chunk = shown[(int(page) - 1) * PAGE_SIZE : int(page) * PAGE_SIZE]
        with st.form("identity_page"):
            typed: dict[str, str] = {}
            for row_start in range(0, len(chunk), COLUMNS):
                cells = st.columns(COLUMNS)
                for cell, crop in zip(
                    cells, chunk[row_start : row_start + COLUMNS], strict=False
                ):
                    with cell:
                        st.image(str(crops_path.parent / crop.image), width=170)
                        note = (
                            ""
                            if crop.reviewed or crop.draft_label is None
                            else " · bozza"
                        )
                        typed[crop.crop_id] = st.text_input(
                            f"{crop.crop_id} · {crop.source_time_sec:.1f} s{note}",
                            value=to_text(crop.label or crop.draft_label, letters),
                            key=f"identity_{crop.crop_id}",
                        )
            annotator = st.text_input(
                "Annotatore", value=os.getenv("BASKETVISION_ANNOTATOR", "user")
            )
            submitted = st.form_submit_button(
                "Salva questa pagina come revisionata", type="primary"
            )
        if submitted:
            try:
                labels = {
                    crop_id: to_label(text, letters) for crop_id, text in typed.items()
                }
                updated = review_crops(manifest, labels, annotator.strip())
                save_atomic(updated, crops_path)
                st.success(f"{len(labels)} crop salvati come revisionati.")
                st.rerun()
            except (ValueError, ValidationError, TeamLabelStorageError) as exc:
                st.error(str(exc))

    st.divider()
    with st.form("identity_review"):
        st.subheader("Chiusura revisione")
        current = manifest.review
        reviewer = st.text_input(
            "Revisore",
            value=current.reviewer
            if current
            else os.getenv("BASKETVISION_ANNOTATOR", "user"),
        )
        completed = st.checkbox(
            "Ho rivisto tutti i crop", value=bool(current and current.completed)
        )
        notes = st.text_area("Note", value=current.notes if current else "")
        review_submitted = st.form_submit_button("Salva stato revisione")
    if review_submitted:
        try:
            review = LabelsReview(
                reviewer=reviewer.strip(), completed=completed, notes=notes
            )
            save_atomic(set_review(manifest, review), crops_path)
            st.success("Stato di revisione salvato.")
            st.rerun()
        except (ValueError, ValidationError, TeamLabelStorageError) as exc:
            st.error(str(exc))


if __name__ == "__main__":
    main()
