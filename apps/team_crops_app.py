"""Streamlit review of the team crop labels (TASK 025, teams/players extension).

Shows the ≈ 300 player crops sampled from the TASK 024 probe, pre-filled with
Claude's draft label when there is one (D035). Saving a page writes the shown
labels as the human labels of those crops (reviewed); the draft fields are
never overwritten. The file is complete when every crop is reviewed and the
reviewer marks the review completed.
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path

import streamlit as st
from pydantic import ValidationError

from basketvision.annotation.roster import RosterStorageError, load_roster
from basketvision.annotation.storage import (
    SegmentStorageError,
    source_from_video_report,
)
from basketvision.annotation.teams import (
    CROP_LABEL_HELP,
    LabelsReview,
    TeamLabelStorageError,
    allowed_crop_labels,
    check_against_roster,
    load_team_crops,
    review_crops,
    save_atomic,
    set_review,
)

DEFAULT_REPORT = "artifacts/runs/task_002_probe/video_report.json"
DEFAULT_ROSTER = "data/annotations/roster.json"
DEFAULT_CROPS = "data/annotations/team_crop_labels.json"
PAGE_SIZE = 30
COLUMNS = 6


def main() -> None:
    st.set_page_config(page_title="BasketVision — Squadre dei crop", layout="wide")
    st.title("BasketVision — Etichette squadra dei crop")
    st.caption(
        "TASK 025 · un'etichetta per crop: la persona principale del riquadro. "
        "Le etichette precompilate sono bozze di Claude da verificare."
    )
    report_path = Path(os.getenv("BASKETVISION_VIDEO_REPORT", DEFAULT_REPORT))
    roster_path = Path(os.getenv("BASKETVISION_ROSTER_PATH", DEFAULT_ROSTER))
    crops_path = Path(os.getenv("BASKETVISION_TEAM_CROPS_PATH", DEFAULT_CROPS))
    try:
        source = source_from_video_report(report_path)
        roster = load_roster(roster_path, source)
        manifest = load_team_crops(crops_path, source)
        allowed = allowed_crop_labels(roster)
    except (
        SegmentStorageError,
        RosterStorageError,
        TeamLabelStorageError,
        ValueError,
    ) as exc:
        st.error(str(exc))
        st.stop()
    problems = check_against_roster(roster, crops=manifest)
    if problems:
        st.warning("Etichette non coerenti con il roster: " + "; ".join(problems[:5]))

    def describe(label: str) -> str:
        team = roster.team(label)
        if team is not None:
            return f"{team.name} ({team.jersey_colors})"
        return CROP_LABEL_HELP.get(label, label)

    reviewed = sum(crop.reviewed for crop in manifest.crops)
    columns = st.columns(3)
    columns[0].metric("Crop", len(manifest.crops))
    columns[1].metric("Revisionati", f"{reviewed}/{len(manifest.crops)}")
    columns[2].metric("Revisione completa", "sì" if manifest.is_complete else "no")
    counts = Counter(crop.label for crop in manifest.crops if crop.reviewed)
    if counts:
        st.caption(
            "Etichette revisionate: "
            + ", ".join(f"{describe(k)}: {v}" for k, v in sorted(counts.items()))
        )

    view = st.radio(
        "Mostra", ["Da revisionare", "Tutti"], horizontal=True, key="crops_view"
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
        with st.form("crops_page"):
            chosen: dict[str, str] = {}
            for row_start in range(0, len(chunk), COLUMNS):
                cells = st.columns(COLUMNS)
                for cell, crop in zip(
                    cells, chunk[row_start : row_start + COLUMNS], strict=False
                ):
                    with cell:
                        st.image(str(crops_path.parent / crop.image), width=150)
                        default = crop.label or crop.draft_label
                        note = (
                            ""
                            if crop.reviewed or crop.draft_label is None
                            else " · bozza"
                        )
                        chosen[crop.crop_id] = st.selectbox(
                            f"{crop.crop_id} · {crop.source_time_sec:.1f} s{note}",
                            allowed,
                            index=allowed.index(default) if default in allowed else 0,
                            format_func=describe,
                            key=f"label_{crop.crop_id}",
                        )
            annotator = st.text_input(
                "Annotatore", value=os.getenv("BASKETVISION_ANNOTATOR", "user")
            )
            submitted = st.form_submit_button(
                "Salva questa pagina come revisionata", type="primary"
            )
        if submitted:
            try:
                updated = review_crops(manifest, chosen, annotator.strip())
                save_atomic(updated, crops_path)
                st.success(f"{len(chosen)} crop salvati come revisionati.")
                st.rerun()
            except (ValueError, ValidationError, TeamLabelStorageError) as exc:
                st.error(str(exc))

    st.divider()
    with st.form("crops_review"):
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
