"""Local Streamlit UI for segment selection, manual ground truth and roster."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import streamlit as st
from pydantic import ValidationError

from basketvision.annotation.roster import (
    RosterStorageError,
    RosterTeam,
    format_players,
    load_roster,
    parse_players,
    remove_team,
    save_roster_atomic,
    upsert_team,
)
from basketvision.annotation.schema import (
    STANDARD_MIN_SEGMENT_DURATION_SEC,
    Difficulty,
    EventLabel,
    GroundTruthAnnotation,
    Observability,
    Segment,
    SegmentManifest,
    SegmentReview,
    SelectionMode,
    SourceVideo,
    resolve_anchor_sec,
)
from basketvision.annotation.storage import (
    GroundTruthStorageError,
    SegmentStorageError,
    import_ground_truth_atomic,
    load_ground_truth,
    load_manifest,
    remove_annotation,
    remove_segment,
    save_ground_truth_atomic,
    save_manifest_atomic,
    source_from_video_report,
    upsert_annotation,
    upsert_segment,
    upsert_segment_review,
)
from basketvision.annotation.teams import TeamLabelStorageError, load_shooter_drafts

DEFAULT_REPORT = "artifacts/runs/task_002_probe/video_report.json"
DEFAULT_FRAMES = "artifacts/runs/task_003_frames"
DEFAULT_SEGMENTS = "data/annotations/segments.json"
DEFAULT_EXTRACTED_SEGMENTS = "data/segments"
DEFAULT_GROUND_TRUTH = "data/annotations/ground_truth.json"
DEFAULT_ROSTER = "data/annotations/roster.json"
DEFAULT_SHOOTER_DRAFTS = "data/annotations/shooter_drafts.json"
NOT_OBSERVABLE = "(non osservabile)"


@st.cache_data(show_spinner=False)
def _read_report(path: str) -> dict[str, object]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _format_time(seconds: float) -> str:
    minutes, remaining = divmod(seconds, 60)
    return f"{int(minutes):02d}:{remaining:06.3f}"


def _parse_optional_timestamp(value: str, field_name: str) -> float | None:
    stripped = value.strip()
    if not stripped:
        return None
    try:
        return float(stripped)
    except ValueError as exc:
        raise ValueError(f"{field_name} deve essere un numero oppure vuoto.") from exc


def _next_event_id(existing_ids: set[str]) -> str:
    index = 1
    while True:
        candidate = f"event_{index:04d}"
        if candidate not in existing_ids:
            return candidate
        index += 1


def _load_extracted_clips(
    directory: Path,
    selection: SegmentManifest,
) -> dict[str, Path]:
    manifest_path = directory / "segments_manifest.json"
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        source = payload["source_video"]
        if source["id"] != selection.source_video.id:
            raise ValueError("il manifest estratto appartiene a un'altra sorgente")
        records = {item["id"]: item for item in payload["segments"]}
        clips: dict[str, Path] = {}
        for segment in selection.segments:
            record = records[segment.id]
            if abs(float(record["source_start_sec"]) - segment.start_sec) > 1e-6:
                raise ValueError(f"inizio non coerente per '{segment.id}'")
            if abs(float(record["source_end_sec"]) - segment.end_sec) > 1e-6:
                raise ValueError(f"fine non coerente per '{segment.id}'")
            relative_path = Path(record["output"]["path"])
            if relative_path.is_absolute() or relative_path.name != str(relative_path):
                raise ValueError("il percorso della clip estratta non è sicuro")
            clip_path = directory / relative_path
            if not clip_path.is_file():
                raise ValueError(f"clip estratta mancante: '{clip_path}'")
            clips[segment.id] = clip_path
        return clips
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise GroundTruthStorageError(
            f"Impossibile caricare le clip estratte da '{directory}': {exc}"
        ) from exc


@st.cache_data(show_spinner=False, max_entries=200)
def _precision_frame(video_path: str, local_time_sec: float) -> bytes:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg non è disponibile nel PATH")
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{local_time_sec:.6f}",
        "-i",
        video_path,
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-c:v",
        "mjpeg",
        "pipe:1",
    ]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("ffmpeg ha superato il timeout per il frame") from exc
    if completed.returncode != 0 or not completed.stdout:
        detail = completed.stderr.decode(errors="replace").strip()
        raise RuntimeError(detail or "ffmpeg non ha prodotto il frame richiesto")
    return completed.stdout


PLAYER_PROXY_MIN_BYTES = 60_000_000


def _player_video(clip_path: Path) -> Path:
    """Lighter copy of a long clip for the browser player only.

    ``st.video`` keeps the whole file in server memory and the browser
    downloads it; a whole-game clip (~160 MB) makes the page stall. The proxy
    keeps the presentation timestamps (passthrough), is 1280 px wide and has a
    keyframe every 0.5 s for scrubbing. Precision frames still read the
    original clip.
    """
    if clip_path.stat().st_size < PLAYER_PROXY_MIN_BYTES:
        return clip_path
    proxy = clip_path.parent / "player" / f"{clip_path.stem}_player.mp4"
    if proxy.is_file() and proxy.stat().st_mtime >= clip_path.stat().st_mtime:
        return proxy
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return clip_path
    proxy.parent.mkdir(parents=True, exist_ok=True)
    partial = proxy.with_suffix(".partial.mp4")
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(clip_path),
        "-an", "-copyts", "-fps_mode", "passthrough", "-vf", "scale=1280:-2",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
        "-force_key_frames", "expr:gte(t,n_forced*0.5)", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(partial),
    ]  # fmt: skip
    with st.spinner("Preparo una copia leggera del video per il player…"):
        completed = subprocess.run(command, check=False, capture_output=True)
    if completed.returncode != 0:
        partial.unlink(missing_ok=True)
        st.warning("Copia leggera non riuscita: uso il video originale.")
        return clip_path
    partial.replace(proxy)
    return proxy


def _ground_truth_ui(
    selection: SegmentManifest,
    extracted_directory: Path,
    ground_truth_path: Path,
    roster_path: Path,
    drafts_path: Path,
) -> None:
    st.divider()
    st.header("Annotazione ground truth")
    st.caption(
        "TASK 006 · tutti i timestamp sono secondi relativi all'MP4 sorgente"
    )
    st.warning(
        "Annota soltanto ciò che è visibile nel video: non usare il tabellone "
        "come prova. Lascia vuoti rilascio o attraversamento se non osservati."
    )

    try:
        clips = _load_extracted_clips(extracted_directory, selection)
        ground_truth = load_ground_truth(ground_truth_path, selection)
        roster = load_roster(roster_path, selection.source_video)
        drafts = load_shooter_drafts(drafts_path, selection.source_video)
    except (GroundTruthStorageError, RosterStorageError, TeamLabelStorageError) as exc:
        st.warning(str(exc))
        return

    metric_columns = st.columns(3)
    metric_columns[0].metric("Eventi", len(ground_truth.annotations))
    metric_columns[1].metric(
        "Revisionati",
        sum(item.reviewed for item in ground_truth.annotations),
    )
    metric_columns[2].metric(
        "Segmenti completati",
        f"{len(selection.segments) - len(ground_truth.pending_segment_ids)}"
        f"/{len(selection.segments)}",
    )
    if ground_truth.is_complete:
        st.success("Ground truth completa e revisionata.")
    else:
        st.info(
            "Ground truth in corso. Completa la revisione di ogni evento e poi "
            "marca il segmento come completato."
        )

    segment_ids = [segment.id for segment in selection.segments]
    active_segment_id = st.selectbox(
        "Segmento da annotare",
        segment_ids,
        key="gt_active_segment",
    )
    active_segment = next(
        segment for segment in selection.segments if segment.id == active_segment_id
    )
    clip_path = clips[active_segment_id]
    duration_sec = active_segment.end_sec - active_segment.start_sec

    cursor_key = f"gt_cursor_{active_segment_id}"
    if cursor_key not in st.session_state:
        st.session_state[cursor_key] = 0.0
    local_cursor = st.number_input(
        "Cursore locale del segmento (secondi)",
        min_value=0.0,
        max_value=float(duration_sec),
        step=0.001,
        format="%.3f",
        key=cursor_key,
    )
    step_columns = st.columns(4)
    steps = [
        (-0.1, "−0,1 s"),
        (-1 / 30, "−1 frame ≈30 fps"),
        (1 / 30, "+1 frame ≈30 fps"),
        (0.1, "+0,1 s"),
    ]
    for column, (delta, label) in zip(step_columns, steps, strict=True):
        if column.button(label, key=f"cursor_{active_segment_id}_{delta}"):
            st.session_state[cursor_key] = min(
                duration_sec,
                max(0.0, float(local_cursor) + delta),
            )
            st.rerun()

    source_cursor = active_segment.start_sec + float(local_cursor)
    st.caption(
        f"Tempo locale {_format_time(float(local_cursor))} → "
        f"tempo sorgente {_format_time(source_cursor)}. "
        "Il player non è considerato frame-perfect."
    )
    st.subheader("Video del segmento")
    st.caption(
        "Usa play/pausa e trascina la barra del player. I tempi mostrati dal "
        "player sono locali al segmento e possono essere inseriti direttamente "
        "nei campi dell'annotazione."
    )
    st.video(str(_player_video(clip_path)), start_time=int(local_cursor))
    if st.toggle(
        "Mostra frame di precisione al cursore numerico",
        value=False,
        key=f"gt_frame_{active_segment_id}",
    ):
        try:
            st.image(
                _precision_frame(str(clip_path), float(local_cursor)),
                caption=f"Frame richiesto a tempo locale {local_cursor:.3f} s",
            )
        except RuntimeError as exc:
            st.error(str(exc))

    segment_annotations = [
        item
        for item in ground_truth.annotations
        if item.segment_id == active_segment_id
    ]
    st.subheader("Tiri annotati")
    if segment_annotations:
        st.dataframe(
            [
                {
                    "event_id": item.event_id,
                    "label": item.label.value,
                    "momento_principale_locale": round(
                        item.anchor_sec - active_segment.start_sec,
                        3,
                    ),
                    "rilascio_locale": (
                        None
                        if item.shot_release_sec is None
                        else round(
                            item.shot_release_sec - active_segment.start_sec,
                            3,
                        )
                    ),
                    "attraversamento_locale": (
                        None
                        if item.rim_crossing_sec is None
                        else round(
                            item.rim_crossing_sec - active_segment.start_sec,
                            3,
                        )
                    ),
                    "osservabilità": item.observability.value,
                    "revisionato": item.reviewed,
                    "tiratore": (
                        "da annotare"
                        if not item.shooter_reviewed
                        else f"{item.shooter_team_id or '–'} "
                        f"#{item.shooter_jersey_number or '–'}"
                    ),
                }
                for item in segment_annotations
            ],
            hide_index=True,
            width="stretch",
        )
        legacy_anchor_ids = []
        for item in segment_annotations:
            observed_anchor_sec = (
                item.rim_crossing_sec
                if item.rim_crossing_sec is not None
                else item.shot_release_sec
            )
            if (
                observed_anchor_sec is not None
                and abs(item.anchor_sec - observed_anchor_sec) > 1e-6
            ):
                legacy_anchor_ids.append(item.event_id)
        if legacy_anchor_ids:
            st.warning(
                "Queste annotazioni sono state create con il vecchio campo "
                f"'anchor': {', '.join(legacy_anchor_ids)}. Selezionale, verifica "
                "rilascio e attraversamento, quindi premi 'Salva annotazione': "
                "il momento principale verrà corretto automaticamente."
            )
        missed_with_crossing_ids = [
            item.event_id
            for item in segment_annotations
            if item.label is EventLabel.MISSED
            and item.rim_crossing_sec is not None
        ]
        if missed_with_crossing_ids:
            st.warning(
                "Verifica queste annotazioni `missed`: "
                f"{', '.join(missed_with_crossing_ids)}. Il campo 'passaggio nel "
                "canestro' significa che la palla è entrata; un contatto col "
                "ferro o il massimo avvicinamento va invece inserito come "
                "momento principale."
            )
    else:
        st.info("Nessuna annotazione salvata per questo segmento.")

    event_choices = ["Nuovo"] + [item.event_id for item in segment_annotations]
    selected_event = st.selectbox(
        "Annotazione da modificare",
        event_choices,
        key="gt_selected_event",
    )
    existing_event = next(
        (
            item
            for item in segment_annotations
            if item.event_id == selected_event
        ),
        None,
    )
    default_event_id = _next_event_id(
        {item.event_id for item in ground_truth.annotations}
    )
    default_annotator = os.getenv("BASKETVISION_ANNOTATOR", "user")
    with st.form("ground_truth_event_form"):
        event_id = st.text_input(
            "ID evento",
            value=existing_event.event_id if existing_event else default_event_id,
            disabled=existing_event is not None,
        )
        label_values = [item.value for item in EventLabel]
        event_label = st.selectbox(
            "Esito",
            label_values,
            index=label_values.index(
                existing_event.label.value if existing_event else EventLabel.MADE.value
            ),
        )
        release_text = st.text_input(
            "Rilascio tiro (secondi locali; vuoto se non osservato)",
            value=(
                ""
                if existing_event is None or existing_event.shot_release_sec is None
                else (
                    f"{existing_event.shot_release_sec - active_segment.start_sec:.3f}"
                )
            ),
        )
        crossing_text = st.text_input(
            "Passaggio della palla nel canestro "
            "(secondi locali; vuoto se non osservato)",
            value=(
                ""
                if existing_event is None or existing_event.rim_crossing_sec is None
                else (
                    f"{existing_event.rim_crossing_sec - active_segment.start_sec:.3f}"
                )
            ),
        )
        fallback_text = st.text_input(
            "Momento principale vicino al ferro "
            "(obbligatorio se il passaggio nel canestro è vuoto)",
            value=(
                ""
                if existing_event is None
                or existing_event.rim_crossing_sec is not None
                else f"{existing_event.anchor_sec - active_segment.start_sec:.3f}"
            ),
            help=(
                "Per un tiro sbagliato usa il contatto col ferro o il massimo "
                "avvicinamento della palla. Per un canestro con passaggio non "
                "visibile usa il miglior istante osservabile. Spiegalo nelle note."
            ),
        )
        st.caption(
            "Il momento principale interno viene ricavato dal passaggio nel "
            "canestro, se visibile; altrimenti usa il riferimento indicato qui. "
            "Il rilascio resta un timestamp separato."
        )
        observability_values = [item.value for item in Observability]
        observability = st.selectbox(
            "Osservabilità",
            observability_values,
            index=observability_values.index(
                existing_event.observability.value
                if existing_event
                else Observability.EVALUABLE.value
            ),
        )
        annotator = st.text_input(
            "Annotatore",
            value=existing_event.annotator if existing_event else default_annotator,
        )
        annotation_notes = st.text_area(
            "Note annotazione",
            value=existing_event.notes if existing_event else "",
        )
        reviewed = st.checkbox(
            "Annotazione revisionata",
            value=existing_event.reviewed if existing_event else False,
        )
        st.markdown("**Tiratore** (estensione squadre e giocatori)")
        draft = None if drafts is None or existing_event is None else drafts.draft(
            existing_event.event_id
        )
        if draft is not None:
            times = ", ".join(f"{t:.2f}" for t in draft.evidence_times_sec)
            st.info(
                f"Bozza di Claude, da verificare: squadra "
                f"{draft.team_id or 'non osservabile'}, numero "
                f"{draft.jersey_number or 'non osservabile'}. {draft.notes} "
                f"(istanti: {times} s)"
            )
        shooter_done = existing_event is not None and existing_event.shooter_reviewed
        team_options = [NOT_OBSERVABLE] + [team.team_id for team in roster.teams]
        if shooter_done:
            default_team = existing_event.shooter_team_id
            default_number = existing_event.shooter_jersey_number
        else:
            default_team = None if draft is None else draft.team_id
            default_number = None if draft is None else draft.jersey_number
        shooter_team = st.selectbox(
            "Squadra del tiratore",
            team_options,
            index=team_options.index(default_team)
            if default_team in team_options
            else 0,
            format_func=lambda value: value
            if value == NOT_OBSERVABLE or roster.team(value) is None
            else f"{roster.team(value).name} ({roster.team(value).jersey_colors})",
        )
        shooter_number_text = st.text_input(
            "Numero di maglia del tiratore (vuoto se non leggibile)",
            value=default_number or "",
        )
        shooter_reviewed = st.checkbox(
            "Tiratore revisionato (senza spunta squadra e numero non vengono salvati)",
            value=shooter_done,
        )
        annotation_submitted = st.form_submit_button(
            "Salva annotazione",
            type="primary",
        )

    if annotation_submitted:
        try:
            release_local_sec = _parse_optional_timestamp(
                release_text,
                "Rilascio tiro",
            )
            crossing_local_sec = _parse_optional_timestamp(
                crossing_text,
                "Passaggio della palla nel canestro",
            )
            fallback_local_sec = _parse_optional_timestamp(
                fallback_text,
                "Momento visibile di riferimento",
            )
            anchor_local_sec = resolve_anchor_sec(
                crossing_local_sec,
                fallback_local_sec,
            )
            if (
                event_label == EventLabel.MISSED.value
                and crossing_local_sec is not None
            ):
                raise ValueError(
                    "Un tiro `missed` non può avere un passaggio osservato nel "
                    "canestro. Lascia vuoto quel campo e usa il momento principale "
                    "vicino al ferro."
                )
            if crossing_local_sec is None and not annotation_notes.strip():
                raise ValueError(
                    "Quando il passaggio nel canestro non è osservato, descrivi "
                    "brevemente nelle note il momento principale scelto."
                )
            annotation = GroundTruthAnnotation(
                event_id=event_id,
                segment_id=active_segment_id,
                label=event_label,
                shot_release_sec=(
                    None
                    if release_local_sec is None
                    else active_segment.start_sec + release_local_sec
                ),
                rim_crossing_sec=(
                    None
                    if crossing_local_sec is None
                    else active_segment.start_sec + crossing_local_sec
                ),
                anchor_sec=active_segment.start_sec + anchor_local_sec,
                annotator=annotator,
                notes=annotation_notes,
                reviewed=reviewed,
                observability=observability,
                shooter_reviewed=shooter_reviewed,
                shooter_team_id=(
                    None
                    if not shooter_reviewed or shooter_team == NOT_OBSERVABLE
                    else shooter_team
                ),
                shooter_jersey_number=(
                    shooter_number_text.strip() or None if shooter_reviewed else None
                ),
            )
            base = (
                ground_truth.upgraded()
                if annotation.shooter_reviewed and ground_truth.schema_version == "1.0"
                else ground_truth
            )
            updated = upsert_annotation(base, annotation)
            save_ground_truth_atomic(updated, ground_truth_path)
            st.success(f"Annotazione '{annotation.event_id}' salvata automaticamente.")
            st.rerun()
        except (ValueError, ValidationError, GroundTruthStorageError) as exc:
            st.error(str(exc))

    if existing_event is not None and st.button(
        "Elimina annotazione",
        type="secondary",
        key="gt_delete_event",
    ):
        updated = remove_annotation(ground_truth, existing_event.event_id)
        save_ground_truth_atomic(updated, ground_truth_path)
        st.success(f"Annotazione '{existing_event.event_id}' eliminata.")
        st.rerun()

    st.caption(
        "Per una scena non valutabile usa `uncertain`, osservabilità "
        "`not_evaluable` e spiega il motivo nelle note."
    )
    existing_review = next(
        (
            item
            for item in ground_truth.segment_reviews
            if item.segment_id == active_segment_id
        ),
        None,
    )
    with st.form("segment_review_form"):
        st.subheader("Chiusura revisione segmento")
        reviewer = st.text_input(
            "Revisore",
            value=existing_review.reviewer if existing_review else default_annotator,
        )
        review_completed = st.checkbox(
            "Ho annotato tutti i tiri visibili e segnalato le scene non valutabili",
            value=existing_review.completed if existing_review else False,
        )
        review_notes = st.text_area(
            "Note revisione segmento",
            value=existing_review.notes if existing_review else "",
        )
        review_submitted = st.form_submit_button("Salva stato revisione")

    if review_submitted:
        try:
            review = SegmentReview(
                segment_id=active_segment_id,
                reviewer=reviewer,
                completed=review_completed,
                notes=review_notes,
            )
            updated = upsert_segment_review(ground_truth, review)
            save_ground_truth_atomic(updated, ground_truth_path)
            st.success("Stato di revisione salvato automaticamente.")
            st.rerun()
        except (ValidationError, GroundTruthStorageError) as exc:
            st.error(str(exc))

    st.subheader("Import / export")
    st.download_button(
        "Esporta ground_truth.json",
        data=ground_truth.model_dump_json(indent=2) + "\n",
        file_name="ground_truth.json",
        mime="application/json",
    )
    imported_file = st.file_uploader(
        "Importa ground_truth.json",
        type=["json"],
        key="gt_import_file",
    )
    if imported_file is not None and st.button(
        "Valida e importa",
        key="gt_import_button",
    ):
        try:
            import_ground_truth_atomic(
                imported_file.getvalue(),
                selection,
                ground_truth_path,
            )
            st.success("Ground truth importata e salvata atomicamente.")
            st.rerun()
        except GroundTruthStorageError as exc:
            st.error(str(exc))


def _roster_ui(source_video: SourceVideo, roster_path: Path) -> None:
    st.divider()
    st.header("Roster delle squadre")
    st.caption(
        "Estensione squadre e giocatori · le due squadre di questa partita, con "
        f"i colori di maglia e, se vuoi, numeri e nomi. Salvato in {roster_path}."
    )
    st.warning(
        "Inserisci solo ciò che conosci di questa partita: il roster è l'unica "
        "fonte di squadre, numeri e nomi, non il tabellone."
    )
    try:
        roster = load_roster(roster_path, source_video)
    except RosterStorageError as exc:
        st.error(str(exc))
        return

    if roster.teams:
        st.dataframe(
            [
                {
                    "team_id": team.team_id,
                    "nome": team.name,
                    "colori maglia": team.jersey_colors,
                    "giocatori": len(team.players),
                }
                for team in roster.teams
            ],
            hide_index=True,
            width="stretch",
        )
    if roster.is_complete:
        st.success("Roster completo: due squadre.")
    else:
        st.info(f"Squadre inserite: {len(roster.teams)}/2.")

    choices = ["Nuova"] + [team.team_id for team in roster.teams]
    selected = st.selectbox("Squadra da modificare", choices, key="roster_team")
    existing = roster.team(selected) if selected != "Nuova" else None
    with st.form("roster_team_form"):
        team_id = st.text_input(
            "ID squadra (es. home, away)",
            value=existing.team_id if existing else "",
            disabled=existing is not None,
        )
        name = st.text_input("Nome squadra", value=existing.name if existing else "")
        jersey_colors = st.text_input(
            "Colori di maglia (descrizione)",
            value=existing.jersey_colors if existing else "",
        )
        players_text = st.text_area(
            "Giocatori (facoltativo): uno per riga, «numero nome» o solo «numero»",
            value=format_players(existing.players) if existing else "",
        )
        annotator = st.text_input(
            "Annotatore",
            value=roster.annotator
            if roster.teams
            else os.getenv("BASKETVISION_ANNOTATOR", "user"),
        )
        submitted = st.form_submit_button("Salva squadra", type="primary")

    if submitted:
        try:
            team = RosterTeam(
                team_id=team_id.strip(),
                name=name.strip(),
                jersey_colors=jersey_colors.strip(),
                players=parse_players(players_text),
            )
            updated = upsert_team(
                roster.model_copy(update={"annotator": annotator.strip()}), team
            )
            save_roster_atomic(updated, roster_path)
            st.success(f"Squadra '{team.team_id}' salvata.")
            st.rerun()
        except (ValueError, ValidationError, RosterStorageError) as exc:
            st.error(str(exc))

    if existing is not None and st.button(
        "Elimina squadra", type="secondary", key="roster_delete"
    ):
        save_roster_atomic(remove_team(roster, existing.team_id), roster_path)
        st.success(f"Squadra '{existing.team_id}' eliminata.")
        st.rerun()


def main() -> None:
    st.set_page_config(page_title="BasketVision — Annotazione", layout="wide")
    st.title("BasketVision — Segmenti e ground truth")
    st.caption("TASK 004–006, 023 · tempi relativi all'MP4 sorgente")

    report_path = Path(os.getenv("BASKETVISION_VIDEO_REPORT", DEFAULT_REPORT))
    frames_directory = Path(os.getenv("BASKETVISION_FRAMES_DIR", DEFAULT_FRAMES))
    segments_path = Path(os.getenv("BASKETVISION_SEGMENTS_PATH", DEFAULT_SEGMENTS))
    extracted_directory = Path(
        os.getenv("BASKETVISION_EXTRACTED_SEGMENTS_DIR", DEFAULT_EXTRACTED_SEGMENTS)
    )
    ground_truth_path = Path(
        os.getenv("BASKETVISION_GROUND_TRUTH_PATH", DEFAULT_GROUND_TRUTH)
    )
    roster_path = Path(os.getenv("BASKETVISION_ROSTER_PATH", DEFAULT_ROSTER))

    try:
        report = _read_report(str(report_path))
        source_video = source_from_video_report(report_path)
        default_selection_mode = (
            SelectionMode.SHORT_VIDEO_PILOT
            if source_video.duration_sec < 3 * STANDARD_MIN_SEGMENT_DURATION_SEC
            else SelectionMode.STANDARD
        )
        manifest = load_manifest(
            segments_path,
            source_video,
            default_selection_mode=default_selection_mode,
        )
    except (OSError, json.JSONDecodeError, SegmentStorageError) as exc:
        st.error(str(exc))
        st.stop()

    video_stream = report["probe"]["video_stream"]  # type: ignore[index]
    metric_columns = st.columns(4)
    metric_columns[0].metric("Durata", _format_time(source_video.duration_sec))
    metric_columns[1].metric(
        "Risoluzione",
        f"{video_stream['width_px']}×{video_stream['height_px']}",  # type: ignore[index]
    )
    metric_columns[2].metric(
        "Segmenti",
        f"{len(manifest.segments)}/{manifest.required_segment_count}",
    )
    metric_columns[3].metric("Sorgente", source_video.id)

    if manifest.selection_mode is SelectionMode.SHORT_VIDEO_PILOT:
        st.warning(
            "Modalità pilota per video corto: seleziona un solo segmento da "
            "60–300 secondi. Il risultato non confronta easy/medium/hard e non "
            "dimostra generalizzazione."
        )

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Anteprima")
        contact_sheet = frames_directory / "contact_sheet.jpg"
        if contact_sheet.exists():
            st.image(str(contact_sheet), caption="Contact sheet PTS-aware del TASK 003")
        preview_second = st.slider(
            "Posizione anteprima (secondi sorgente)",
            min_value=0,
            max_value=max(0, int(source_video.duration_sec) - 1),
            value=0,
            step=1,
        )
        if st.toggle("Carica player video locale", value=False):
            st.video(source_video.path, start_time=preview_second)
        else:
            st.caption(
                "Il player è opt-in: cambiare i campi non rielabora l'intero video."
            )

    with right:
        st.subheader("Selezioni correnti")
        if manifest.segments:
            st.dataframe(
                [
                    {
                        "id": item.id,
                        "difficoltà": item.difficulty.value,
                        "inizio": _format_time(item.start_sec),
                        "fine": _format_time(item.end_sec),
                        "durata_s": round(item.end_sec - item.start_sec, 3),
                    }
                    for item in manifest.segments
            ],
            hide_index=True,
            width="stretch",
        )
        else:
            st.info("Nessun segmento salvato.")

        missing = [item.value for item in manifest.missing_difficulties]
        st.progress(len(manifest.segments) / manifest.required_segment_count)
        if manifest.is_complete:
            if manifest.selection_mode is SelectionMode.SHORT_VIDEO_PILOT:
                st.success("Selezione pilota completa: un segmento salvato.")
            else:
                st.success("Selezione completa: easy, medium e hard.")
        else:
            if manifest.selection_mode is SelectionMode.SHORT_VIDEO_PILOT:
                st.caption("Manca il segmento pilota.")
            else:
                st.caption("Mancano: " + ", ".join(missing))

    st.divider()
    st.subheader("Aggiungi o modifica")
    choices = ["Nuovo"] + [item.id for item in manifest.segments]
    selected_choice = st.selectbox("Elemento", choices)
    existing = next(
        (item for item in manifest.segments if item.id == selected_choice),
        None,
    )

    default_end = min(
        source_video.duration_sec,
        manifest.minimum_segment_duration_sec,
    )
    with st.form("segment_form"):
        segment_id = st.text_input(
            "ID segmento",
            value=existing.id if existing else "segment_01",
            disabled=existing is not None,
        )
        difficulty_values = [item.value for item in Difficulty]
        default_difficulty = existing.difficulty.value if existing else "easy"
        difficulty = st.selectbox(
            "Difficoltà",
            difficulty_values,
            index=difficulty_values.index(default_difficulty),
        )
        start_sec = st.number_input(
            "Inizio (secondi sorgente)",
            min_value=0.0,
            max_value=float(source_video.duration_sec),
            value=float(existing.start_sec if existing else 0.0),
            step=1.0,
            format="%.3f",
        )
        end_sec = st.number_input(
            "Fine (secondi sorgente)",
            min_value=0.0,
            max_value=float(source_video.duration_sec),
            value=float(existing.end_sec if existing else default_end),
            step=1.0,
            format="%.3f",
        )
        notes = st.text_area("Note", value=existing.notes if existing else "")
        submitted = st.form_submit_button("Salva segmento", type="primary")

    if submitted:
        try:
            segment = Segment(
                id=segment_id,
                start_sec=start_sec,
                end_sec=end_sec,
                difficulty=difficulty,
                notes=notes,
            )
            updated = upsert_segment(manifest, segment)
            save_manifest_atomic(updated, segments_path)
            st.success(f"Segmento '{segment.id}' salvato in {segments_path}.")
            st.rerun()
        except (ValidationError, SegmentStorageError) as exc:
            st.error(str(exc))

    if existing is not None and st.button("Elimina segmento", type="secondary"):
        updated = remove_segment(manifest, existing.id)
        save_manifest_atomic(updated, segments_path)
        st.success(f"Segmento '{existing.id}' eliminato.")
        st.rerun()

    if manifest.is_complete:
        _ground_truth_ui(
            manifest,
            extracted_directory,
            ground_truth_path,
            roster_path,
            Path(os.getenv("BASKETVISION_SHOOTER_DRAFTS_PATH", DEFAULT_SHOOTER_DRAFTS)),
        )
    else:
        st.info("Completa la selezione dei segmenti prima di annotare la ground truth.")

    _roster_ui(source_video, roster_path)


if __name__ == "__main__":
    main()
