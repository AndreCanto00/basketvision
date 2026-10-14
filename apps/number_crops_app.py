"""Streamlit review of the jersey-number crop labels (TASK 028, D038).

Shows the ≈ 200 crops of the detector's ``number`` boxes sampled from the
TASK 024 probe, pre-filled with Claude's draft (read by eye, no OCR). Each
crop gets the digits as printed, ``?`` (illegible) or ``x`` (not a number).
Saving a page writes the shown values as the human labels of those crops
(reviewed); the draft fields are never overwritten.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path

import streamlit as st
from pydantic import ValidationError

from basketvision.annotation.numbers import (
    ILLEGIBLE,
    NOT_NUMBER,
    load_number_crops,
)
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
DEFAULT_CROPS = "data/annotations/number_crop_labels.json"
PAGE_SIZE = 40
COLUMNS = 8
SHORTHAND = {"?": ILLEGIBLE, "x": NOT_NUMBER}


def to_label(text: str) -> str:
    """Digits, ``?`` or ``x`` typed by the reviewer, as a stored label."""
    value = text.strip().lower()
    if value in SHORTHAND:
        return SHORTHAND[value]
    if re.fullmatch(r"[0-9]{1,2}", value):
        return value
    raise ValueError(f"'{text}': scrivi 1-2 cifre, '?' o 'x'")


def to_text(label: str | None) -> str:
    inverse = {v: k for k, v in SHORTHAND.items()}
    return "" if label is None else inverse.get(label, label)


def main() -> None:
    st.set_page_config(page_title="BasketVision — Numeri di maglia", layout="wide")
    st.title("BasketVision — Numeri di maglia dei crop")
    st.caption(
        "TASK 028 · il numero nel riquadro come stampato (es. 2, 22, 0): "
        "`?` = presente ma non leggibile con certezza, `x` = non è un numero. "
        "I valori precompilati sono bozze di Claude (a occhio, senza OCR)."
    )
    report_path = Path(os.getenv("BASKETVISION_VIDEO_REPORT", DEFAULT_REPORT))
    crops_path = Path(os.getenv("BASKETVISION_NUMBER_CROPS_PATH", DEFAULT_CROPS))
    try:
        source = source_from_video_report(report_path)
        manifest = load_number_crops(crops_path, source)
    except (SegmentStorageError, TeamLabelStorageError) as exc:
        st.error(str(exc))
        st.stop()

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
        "Mostra", ["Da revisionare", "Tutti"], horizontal=True, key="numbers_view"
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
        with st.form("numbers_page"):
            typed: dict[str, str] = {}
            for row_start in range(0, len(chunk), COLUMNS):
                cells = st.columns(COLUMNS)
                for cell, crop in zip(
                    cells, chunk[row_start : row_start + COLUMNS], strict=False
                ):
                    with cell:
                        st.image(str(crops_path.parent / crop.image), width=130)
                        note = (
                            ""
                            if crop.reviewed or crop.draft_label is None
                            else " · bozza"
                        )
                        typed[crop.crop_id] = st.text_input(
                            f"{crop.crop_id} · {crop.source_time_sec:.1f} s{note}",
                            value=to_text(crop.label or crop.draft_label),
                            key=f"number_{crop.crop_id}",
                        )
            annotator = st.text_input(
                "Annotatore", value=os.getenv("BASKETVISION_ANNOTATOR", "user")
            )
            submitted = st.form_submit_button(
                "Salva questa pagina come revisionata", type="primary"
            )
        if submitted:
            try:
                labels = {crop_id: to_label(text) for crop_id, text in typed.items()}
                updated = review_crops(manifest, labels, annotator.strip())
                save_atomic(updated, crops_path)
                st.success(f"{len(labels)} crop salvati come revisionati.")
                st.rerun()
            except (ValueError, ValidationError, TeamLabelStorageError) as exc:
                st.error(str(exc))

    st.divider()
    with st.form("numbers_review"):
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
