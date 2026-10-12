"""Local Streamlit UI for manual per-scene hoop ROIs (TASK 010)."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from pydantic import ValidationError

from basketvision.annotation.hoop import (
    HoopRoiEntry,
    HoopRoiManifest,
    HoopRoiStorageError,
    HoopSide,
    HoopStatus,
    import_hoop_rois_atomic,
    load_hoop_rois,
    next_entry_id,
    remove_entry,
    save_hoop_rois_atomic,
    upsert_entry,
)
from basketvision.annotation.storage import (
    SegmentStorageError,
    load_manifest,
    source_from_video_report,
)
from basketvision.models.base import Roi

DEFAULT_REPORT = "artifacts/runs/task_002_probe/video_report.json"
DEFAULT_SEGMENTS = "data/annotations/segments.json"
DEFAULT_HOOP_ROIS = "data/annotations/hoop_rois.json"
DEFAULT_BOX_SIZE = (120, 100)
ZOOM_MARGIN = 2.0

STATUS_LABELS = {
    HoopStatus.VISIBLE.value: "Visibile",
    HoopStatus.NOT_VISIBLE.value: "Non visibile",
}
SIDE_LABELS = {HoopSide.LEFT.value: "Sinistra", HoopSide.RIGHT.value: "Destra"}


@st.cache_data(show_spinner=False)
def _read_report(path: str) -> dict[str, object]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False, max_entries=300)
def _source_frame(video_path: str, source_time_sec: float) -> bytes:
    """First decoded frame at/after the requested source time (accurate seek)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg non è disponibile nel PATH")
    completed = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-noautorotate",
            "-ss", f"{source_time_sec:.6f}", "-i", video_path,
            "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "pipe:1",
        ],
        check=False,
        capture_output=True,
        timeout=60,
    )  # fmt: skip
    if completed.returncode != 0 or not completed.stdout:
        detail = completed.stderr.decode(errors="replace").strip()
        raise RuntimeError(detail or "ffmpeg non ha prodotto il frame richiesto")
    return completed.stdout


def _format_time(seconds: float) -> str:
    minutes, remaining = divmod(seconds, 60)
    return f"{int(minutes):02d}:{remaining:06.3f}"


def _prefill_box(
    manifest: HoopRoiManifest,
    editing: HoopRoiEntry | None,
    time_sec: float,
    width: int,
    height: int,
) -> Roi:
    if editing is not None and editing.box is not None:
        return editing.box
    earlier = [
        entry
        for entry in manifest.entries
        if entry.box is not None and entry.keyframe_sec <= time_sec
    ]
    if earlier:
        box = max(earlier, key=lambda entry: entry.keyframe_sec).box
        assert box is not None
        return box
    box_w, box_h = DEFAULT_BOX_SIZE
    x1, y1 = (width - box_w) // 2, (height - box_h) // 3
    return Roi(x1=x1, y1=y1, x2=x1 + box_w, y2=y1 + box_h)


def _draw_frame(
    frame: Image.Image,
    active: HoopRoiEntry | None,
    proposal: Roi | None,
) -> Image.Image:
    canvas = frame.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    if active is not None and active.box is not None:
        box = active.box
        draw.rectangle((box.x1, box.y1, box.x2, box.y2), outline=(40, 220, 90), width=4)
    if proposal is not None:
        draw.rectangle(
            (proposal.x1, proposal.y1, proposal.x2, proposal.y2),
            outline=(255, 140, 0),
            width=3,
        )
    return canvas


def _draw_grid(image: Image.Image, step: int = 100) -> Image.Image:
    """Pixel-coordinate grid so box values can be read off the frame."""
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=18)
    for x in range(step, canvas.width, step):
        major = x % (5 * step) == 0
        draw.line(
            (x, 0, x, canvas.height), fill=(255, 255, 255), width=2 if major else 1
        )
        draw.text((x + 3, 3), str(x), fill=(255, 255, 0), font=font)
    for y in range(step, canvas.height, step):
        major = y % (5 * step) == 0
        draw.line(
            (0, y, canvas.width, y), fill=(255, 255, 255), width=2 if major else 1
        )
        draw.text((3, y + 3), str(y), fill=(255, 255, 0), font=font)
    return canvas


def _zoom(frame: Image.Image, box: Roi) -> Image.Image:
    pad_x = int((box.x2 - box.x1) * ZOOM_MARGIN)
    pad_y = int((box.y2 - box.y1) * ZOOM_MARGIN)
    region = (
        max(0, box.x1 - pad_x),
        max(0, box.y1 - pad_y),
        min(frame.width, box.x2 + pad_x),
        min(frame.height, box.y2 + pad_y),
    )
    crop = _draw_frame(frame, None, box).crop(region)
    factor = 480 / max(crop.width, 1)
    return crop.resize(
        (480, max(1, round(crop.height * factor))), Image.Resampling.LANCZOS
    )


def main() -> None:
    st.set_page_config(page_title="BasketVision — ROI canestro", layout="wide")
    st.title("BasketVision — ROI del canestro per scena")
    st.caption(
        "TASK 010 · tempi relativi all'MP4 sorgente · fuori dagli intervalli "
        "salvati la posizione del canestro è sconosciuta"
    )

    report_path = Path(os.getenv("BASKETVISION_VIDEO_REPORT", DEFAULT_REPORT))
    segments_path = Path(os.getenv("BASKETVISION_SEGMENTS_PATH", DEFAULT_SEGMENTS))
    rois_path = Path(os.getenv("BASKETVISION_HOOP_ROIS_PATH", DEFAULT_HOOP_ROIS))

    try:
        report = _read_report(str(report_path))
        source_video = source_from_video_report(report_path)
        stream = report["probe"]["video_stream"]  # type: ignore[index]
        width = int(stream["width_px"])  # type: ignore[index]
        height = int(stream["height_px"])  # type: ignore[index]
        selection = load_manifest(segments_path, source_video)
        manifest = load_hoop_rois(
            rois_path, source_video, frame_width_px=width, frame_height_px=height
        )
    except (OSError, json.JSONDecodeError, SegmentStorageError) as exc:
        st.error(str(exc))
        st.stop()
    if not selection.segments:
        st.info("Nessun segmento selezionato: completa prima il TASK 004.")
        st.stop()

    segment_ids = [segment.id for segment in selection.segments]
    segment_id = st.sidebar.selectbox("Segmento", segment_ids)
    segment = next(s for s in selection.segments if s.id == segment_id)
    annotator = st.sidebar.text_input("Annotatore", value="user")

    coverage = manifest.coverage(segment.start_sec, segment.end_sec)
    duration = segment.end_sec - segment.start_sec
    columns = st.columns(4)
    columns[0].metric("Segmento", f"{segment.start_sec:.1f}–{segment.end_sec:.1f} s")
    columns[1].metric("Canestro visibile", f"{coverage['visible']:.1f} s")
    columns[2].metric("Non visibile", f"{coverage['not_visible']:.1f} s")
    columns[3].metric("Sconosciuto", f"{coverage['unknown']:.1f} s")
    st.progress(1 - coverage["unknown"] / duration if duration > 0 else 0.0)

    in_segment = [
        entry
        for entry in manifest.entries
        if entry.valid_to_sec > segment.start_sec
        and entry.valid_from_sec < segment.end_sec
    ]
    if in_segment:
        st.dataframe(
            [
                {
                    "id": entry.id,
                    "keyframe": _format_time(entry.keyframe_sec),
                    "da_s": round(entry.valid_from_sec, 3),
                    "a_s": round(entry.valid_to_sec, 3),
                    "stato": STATUS_LABELS[entry.status.value],
                    "lato": SIDE_LABELS[entry.side.value] if entry.side else "",
                    "box": (
                        f"{entry.box.x1},{entry.box.y1},{entry.box.x2},{entry.box.y2}"
                        if entry.box
                        else ""
                    ),
                    "note": entry.notes,
                }
                for entry in in_segment
            ],
            hide_index=True,
            width="stretch",
        )

    time_sec = st.slider(
        "Tempo sorgente (s)",
        min_value=float(segment.start_sec),
        max_value=float(segment.end_sec),
        value=float(segment.start_sec),
        step=0.1,
        format="%.1f",
        key="hoop_time",
    )
    active = manifest.entry_at(time_sec)
    choices = ["Nuovo", *[entry.id for entry in in_segment]]
    default_choice = choices.index(active.id) if active and active.id in choices else 0
    choice = st.selectbox(
        "Elemento da creare o modificare", choices, index=default_choice
    )
    editing = next((e for e in manifest.entries if e.id == choice), None)
    key = f"{choice}_{time_sec:.3f}"

    status_value = st.radio(
        "Stato del canestro",
        list(STATUS_LABELS),
        format_func=STATUS_LABELS.get,
        index=0 if editing is None else list(STATUS_LABELS).index(editing.status.value),
        horizontal=True,
        key=f"status_{key}",
    )
    visible = status_value == HoopStatus.VISIBLE.value
    proposal: Roi | None = None
    side_value: str | None = None
    box_error: str | None = None
    if visible:
        side_value = st.radio(
            "Lato",
            list(SIDE_LABELS),
            format_func=SIDE_LABELS.get,
            index=(
                list(SIDE_LABELS).index(editing.side.value)
                if editing and editing.side
                else 0
            ),
            horizontal=True,
            key=f"side_{key}",
        )
        prefill = _prefill_box(manifest, editing, time_sec, width, height)
        box_columns = st.columns(4)
        values = []
        for column, label, current, limit in zip(
            box_columns,
            ("x1", "y1", "x2", "y2"),
            (prefill.x1, prefill.y1, prefill.x2, prefill.y2),
            (width, height, width, height),
            strict=True,
        ):
            values.append(
                column.number_input(
                    label,
                    min_value=0,
                    max_value=limit,
                    value=int(current),
                    step=2,
                    key=f"{label}_{key}",
                )
            )
        try:
            proposal = Roi(x1=values[0], y1=values[1], x2=values[2], y2=values[3])
        except ValidationError:
            box_error = "Il rettangolo deve avere larghezza e altezza positive."
            st.error(box_error)

    try:
        frame = Image.open(io.BytesIO(_source_frame(source_video.path, time_sec)))
        frame.load()
    except (RuntimeError, OSError) as exc:
        st.error(f"Impossibile leggere il frame: {exc}")
        st.stop()
    show_grid = st.toggle("Griglia coordinate (ogni 100 px)", value=True)
    preview = _draw_frame(frame, active if active is not editing else None, proposal)
    left, right = st.columns([3, 2])
    left.image(
        _draw_grid(preview) if show_grid else preview,
        caption=(
            f"Sorgente {time_sec:.1f} s · verde = intervallo attivo "
            f"({active.id if active else 'nessuno'}) · arancione = proposta"
        ),
        width="stretch",
    )
    if proposal is not None:
        right.image(_zoom(frame, proposal), caption="Zoom sul rettangolo proposto")
    elif active is None:
        right.warning("Nessun intervallo copre questo istante: canestro sconosciuto.")

    following = [
        e.valid_from_sec
        for e in manifest.entries
        if e.valid_from_sec > time_sec and e is not editing
    ]
    default_to = min([segment.end_sec, *following])
    interval = st.columns(2)
    valid_from = interval[0].number_input(
        "Valido da (s sorgente)",
        min_value=0.0,
        max_value=float(source_video.duration_sec),
        value=float(editing.valid_from_sec if editing else time_sec),
        step=0.1,
        format="%.3f",
        key=f"from_{key}",
    )
    valid_to = interval[1].number_input(
        "Valido fino a (s sorgente, escluso)",
        min_value=0.0,
        max_value=float(source_video.duration_sec),
        value=float(editing.valid_to_sec if editing else default_to),
        step=0.1,
        format="%.3f",
        key=f"to_{key}",
    )
    notes = st.text_area(
        "Note", value=editing.notes if editing else "", key=f"notes_{key}"
    )

    buttons = st.columns(2)
    if buttons[0].button("Salva ROI", type="primary", disabled=box_error is not None):
        try:
            entry = HoopRoiEntry(
                id=editing.id if editing else next_entry_id(manifest),
                keyframe_sec=editing.keyframe_sec if editing else time_sec,
                valid_from_sec=valid_from,
                valid_to_sec=valid_to,
                status=status_value,
                side=side_value if visible else None,
                box=proposal if visible else None,
                annotator=annotator,
                notes=notes,
            )
            save_hoop_rois_atomic(upsert_entry(manifest, entry), rois_path)
            st.success(f"ROI '{entry.id}' salvata in {rois_path}.")
            st.rerun()
        except (ValidationError, HoopRoiStorageError) as exc:
            st.error(str(exc))
    if editing is not None and buttons[1].button("Elimina ROI"):
        save_hoop_rois_atomic(remove_entry(manifest, editing.id), rois_path)
        st.success(f"ROI '{editing.id}' eliminata.")
        st.rerun()

    st.divider()
    st.download_button(
        "Esporta JSON",
        data=manifest.model_dump_json(indent=2) + "\n",
        file_name="hoop_rois.json",
        mime="application/json",
    )
    uploaded = st.file_uploader("Importa JSON", type=["json"])
    if uploaded is not None and st.button("Conferma importazione"):
        try:
            import_hoop_rois_atomic(
                uploaded.getvalue(),
                source_video,
                rois_path,
                frame_width_px=width,
                frame_height_px=height,
            )
            st.success("ROI importate e salvate atomicamente.")
            st.rerun()
        except HoopRoiStorageError as exc:
            st.error(str(exc))
    st.caption(
        "Controllo visivo: `uv run basketvision hoop render --segment "
        f"{segment_id} --out artifacts/runs/hoop_check/{segment_id}.mp4`"
    )


if __name__ == "__main__":
    main()
