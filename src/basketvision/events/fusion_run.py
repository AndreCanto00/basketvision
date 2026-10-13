"""Build ``events.json`` from one or more TASK 014 ``shots.json`` (TASK 015).

Each input chain is verified by SHA-256 (shots → candidates → hoop and ball
tracks) before use. Outputs, staged and moved into place at the end:
``events.json`` (validated by :class:`EventsManifest` before writing),
``discarded_candidates.json``, ``config_snapshot.yaml`` and ``report.md``.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from basketvision.annotation.schema import SourceVideo
from basketvision.errors import BasketVisionError
from basketvision.events.fusion import (
    Draft,
    anchor_for,
    fuse,
    load_event_fusion_config,
    review_reason,
)
from basketvision.events.schema import (
    EventsManifest,
    EventStatus,
    Evidence,
    FrameRef,
    Provenance,
    RunInfo,
    RunInput,
)
from basketvision.events.shot_candidates_run import load_json_file
from basketvision.utils.files import atomic_write_text, sha256_file


class EventFusionError(BasketVisionError):
    """Raised when events cannot be fused from the given inputs."""


def _verified(path: str | Path, expected_sha: str, what: str) -> Path:
    file = Path(path)
    if not file.is_file():
        raise EventFusionError(f"The {what} '{file}' does not exist.")
    if sha256_file(file) != expected_sha:
        raise EventFusionError(
            f"The {what} '{file}' changed since it was used (SHA-256 mismatch)."
        )
    return file


def _int_box(box: Any) -> tuple[int, int, int, int]:
    if isinstance(box, dict):
        box = (box["x1"], box["y1"], box["x2"], box["y2"])
    x1, y1, x2, y2 = (round(v) for v in box)
    return (x1, y1, x2, y2)


def evidence_interval(
    start_sec: float, end_sec: float, anchor_sec: float, half_window_sec: float
) -> tuple[float, float]:
    """Evidence bounds around the anchor, inside the shot window, in ms.

    Rounded before frames are selected: frame times carry 6 decimals, so a
    frame chosen against unrounded bounds can fall outside the stored ones.
    """
    return (
        round(max(start_sec, anchor_sec - half_window_sec), 3),
        round(min(end_sec, anchor_sec + half_window_sec), 3),
    )


def drafts_from_shots(
    shots_path: Path, half_window_sec: float
) -> tuple[list[Draft], list[dict[str, Any]], dict[str, Any], list[RunInput]]:
    """Drafts, discarded candidates, source video and verified input files."""
    shots = load_json_file(shots_path, "shots")
    inputs = shots["inputs"]
    candidates_file = _verified(
        inputs["candidates_path"], inputs["candidates_sha256"], "candidates file"
    )
    candidates = load_json_file(candidates_file, "candidates")
    c_inputs = candidates["inputs"]
    hoop_file = _verified(
        c_inputs["hoop_track_path"], c_inputs["hoop_track_sha256"], "hoop track"
    )
    ball_file = _verified(
        c_inputs["ball_tracks_path"], c_inputs["ball_tracks_sha256"], "ball tracks"
    )
    hoop = load_json_file(hoop_file, "hoop track")
    ball = load_json_file(ball_file, "ball tracks")
    hoop_boxes = {f["decode_index"]: f["box"] for f in hoop["frames"]}
    observed = [f for f in ball["frames"] if f["status"] == "observed"]
    model = ball["inputs"].get("model")
    if not model:
        raise EventFusionError(
            f"'{ball_file}' records no detector model; provenance is required."
        )
    ball_sha = c_inputs["ball_tracks_sha256"]
    provenance = (
        Provenance(
            stage="ball_detector",
            model_key=model["model_key"],
            variant=model["variant"],
            revision=model["revision"],
            weights_sha256=model["weights_sha256"],
            device=model["device"],
        ),
        Provenance(stage="hoop_track", file=hoop_file.as_posix(),
                   sha256=c_inputs["hoop_track_sha256"]),
        Provenance(stage="ball_tracks", file=ball_file.as_posix(), sha256=ball_sha),
        Provenance(stage="shot_candidates", file=candidates_file.as_posix(),
                   sha256=inputs["candidates_sha256"]),
        Provenance(stage="shot_rules", file=shots_path.as_posix(),
                   sha256=sha256_file(shots_path)),
    )  # fmt: skip
    segment = shots["segment"]
    by_candidate = {c["candidate_id"]: c for c in candidates["candidates"]}
    drafts: list[Draft] = []
    discarded: list[dict[str, Any]] = []
    for shot in shots["shots"]:
        if shot["decision"] == "not_a_shot":
            discarded.append(
                {
                    "candidate_id": shot["candidate_id"],
                    "segment_id": segment["id"],
                    "window_sec": [shot["start_sec"], shot["end_sec"]],
                    "reason": "not_a_shot",
                    "rule_reasons": shot["reasons"],
                }
            )
            continue
        candidate = by_candidate[shot["candidate_id"]]
        anchor, anchor_type, crossing = anchor_for(shot, candidate)
        lo, hi = evidence_interval(
            shot["start_sec"], shot["end_sec"], anchor, half_window_sec
        )
        frames = [f for f in observed if lo <= f["source_time_sec"] <= hi]
        clip = shot.get("clip")
        evidence = Evidence(
            kind="ball_rim_trajectory",
            start_sec=lo,
            end_sec=hi,
            frame_refs=[
                FrameRef(
                    decode_index=f["decode_index"], source_time_sec=f["source_time_sec"]
                )
                for f in frames
            ],
            ball_boxes_xyxy=[_int_box(f["box"]) for f in frames],
            rim_boxes_xyxy=[
                None
                if hoop_boxes.get(f["decode_index"]) is None
                else _int_box(hoop_boxes[f["decode_index"]])
                for f in frames
            ],
            ball_tracks_file=ball_file.as_posix(),
            ball_tracks_sha256=ball_sha,
            debug_clip=None if clip is None else (shots_path.parent / clip).as_posix(),
        )
        status = EventStatus(shot["decision"])
        drafts.append(
            Draft(
                status=status,
                segment_id=segment["id"],
                segment_start_sec=segment["start_sec"],
                segment_end_sec=segment["end_sec"],
                candidate_id=shot["candidate_id"],
                hoop_side=shot.get("hoop_side"),
                rim_crossing_sec=crossing,
                anchor_sec=round(anchor, 3),
                anchor_type=anchor_type,
                event_score=shot["score"],
                reasons=tuple(shot["reasons"]),
                review_reason=review_reason(shot["reasons"])
                if status is EventStatus.UNCERTAIN
                else None,
                evidence=(evidence,),
                provenance=provenance,
            )
        )
    files = [
        RunInput(path=p.as_posix(), sha256=sha256_file(p))
        for p in (shots_path, candidates_file, hoop_file, ball_file)
    ]
    return drafts, discarded, ball["inputs"]["source_video"], files


def _render_report(manifest: EventsManifest, discarded: list[dict[str, Any]]) -> str:
    lines = [
        f"# Events — run {manifest.run.id}",
        "",
        f"Generated {manifest.run.created_at_utc}. Source "
        f"`{manifest.source_video.path}` ({manifest.source_video.id}). Times are "
        "seconds from the start of the source video. `shot_release_sec` is null "
        "because no stage observes the release yet; team, player and points are "
        "null by design. `event_score` is a heuristic, not a probability.",
        "",
        "| Event | Status | Anchor (s) | Anchor type | Rim crossing (s) | Score | "
        "Clip (s) | Candidate | Review reason |",
        "|---|---|---:|---|---:|---:|---|---|---|",
    ]
    for e in manifest.events:
        crossing = "–" if e.rim_crossing_sec is None else f"{e.rim_crossing_sec:.3f}"
        score = "–" if e.event_score is None else f"{e.event_score:.2f}"
        merged = (
            f" (+{', '.join(e.merged_candidate_ids)})" if e.merged_candidate_ids else ""
        )
        lines.append(
            f"| {e.id} | {e.status.value} | {e.anchor_sec:.3f} | "
            f"{e.anchor_type.value} | "
            f"{crossing} | {score} | {e.clip.start_sec:.2f}–{e.clip.end_sec:.2f} | "
            f"{e.segment_id}/{e.candidate_id}{merged} | {e.review_reason or '–'} |"
        )
    lines += [
        "",
        "Evidence frames per event (observed ball boxes): "
        + ", ".join(f"{e.id} {len(e.evidence[0].frame_refs)}" for e in manifest.events)
        + ".",
        "",
        "## Discarded candidates",
        "",
        "| Segment | Candidate | Reason | Rule reasons |",
        "|---|---|---|---|",
    ]
    for d in discarded:
        lines.append(
            f"| {d['segment_id']} | {d['candidate_id']} | {d['reason']} | "
            f"{', '.join(d.get('rule_reasons', [])) or '–'} |"
        )
    return "\n".join(lines) + "\n"


def run_event_fusion(
    shots_paths: list[str | Path],
    output_directory: str | Path,
    *,
    config_path: str | Path,
) -> Path:
    destination = Path(output_directory)
    if destination.exists():
        raise EventFusionError(
            f"Output already exists; refusing to overwrite: '{destination}'."
        )
    if not shots_paths:
        raise EventFusionError("At least one shots.json is required.")
    config_file = Path(config_path)
    config = load_event_fusion_config(config_file)
    drafts: list[Draft] = []
    discarded: list[dict[str, Any]] = []
    inputs: dict[str, RunInput] = {}
    source: dict[str, Any] | None = None
    for path in shots_paths:
        d, x, video, files = drafts_from_shots(
            Path(path), config.evidence_half_window_sec
        )
        if source is not None and video["id"] != source["id"]:
            raise EventFusionError("The shots files come from different videos.")
        source = video
        drafts += d
        discarded += x
        inputs |= {f.path: f for f in files}
    assert source is not None
    events, filtered = fuse(drafts, config, duration_sec=source["duration_sec"])
    discarded += filtered
    manifest = EventsManifest(
        source_video=SourceVideo(
            id=source["id"], path=source["path"], duration_sec=source["duration_sec"]
        ),
        run=RunInfo(
            id=destination.name,
            created_at_utc=datetime.now(UTC).isoformat(timespec="seconds"),
            config_snapshot="config_snapshot.yaml",
            inputs=list(inputs.values()),
        ),
        events=events,
    )

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    try:
        atomic_write_text(
            staging / "events.json", manifest.model_dump_json(indent=1) + "\n"
        )
        atomic_write_text(
            staging / "discarded_candidates.json",
            json.dumps({"schema_version": "1.0", "discarded": discarded}, indent=1)
            + "\n",
        )
        shutil.copyfile(config_file, staging / "config_snapshot.yaml")
        atomic_write_text(staging / "report.md", _render_report(manifest, discarded))
        os.replace(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination
