"""Apply the TASK 014 rules to the TASK 013 candidates of one segment.

Outputs, staged and moved into place at the end: ``shots.json``,
``report.md`` and, unless disabled, one debug clip per candidate with the
decision and reasons in its header (``clips/cand_NNNN.mp4``).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from basketvision.errors import BasketVisionError
from basketvision.events.shot_candidates import match_ground_truth
from basketvision.events.shot_candidates_run import (
    annotated_events,
    join_tracks,
    load_json_file,
    render_candidate_clips,
)
from basketvision.events.shot_rules import (
    Decision,
    Sample,
    ShotRulesConfig,
    classify,
    load_shot_rules_config,
)
from basketvision.utils.files import atomic_write_text, sha256_file

NO_ANNOTATED_SHOT = "no_annotated_shot"


class ShotRulesError(BasketVisionError):
    """Raised when the rules cannot run on the given inputs."""


def _expected(match: dict[str, Any], candidate_id: str) -> str:
    labels = [
        row["label"] for row in match["events"] if candidate_id in row["candidates"]
    ]
    if not labels:
        return NO_ANNOTATED_SHOT
    return labels[0] if len(set(labels)) == 1 else "+".join(sorted(set(labels)))


def _agrees(decision: str, expected: str) -> bool | None:
    """True/False against the annotation; None when the decision is uncertain."""
    if decision == Decision.UNCERTAIN:
        return None
    if expected == NO_ANNOTATED_SHOT:
        return decision == Decision.NOT_A_SHOT
    return decision == expected


def _sensitivity(shot: dict[str, Any], config: ShotRulesConfig) -> list[str]:
    """Deciding measurements next to their thresholds (for the report)."""
    notes = []
    if shot["highest_dy_widths"] is not None:
        notes.append(
            f"highest ball dy {shot['highest_dy_widths']:.2f} "
            f"(above rim if ≤ −{config.above_min_widths:g})"
        )
    if shot["crossing_dx_widths"] is not None:
        notes.append(
            f"crossing abs(dx) {abs(shot['crossing_dx_widths']):.2f} "
            f"(through rim if ≤ {config.rim_half_width_widths:g})"
        )
    if shot["exit_max_dx_widths"] is not None and shot["exit_below_sec"] is not None:
        notes.append(
            f"exit max abs(dx) {shot['exit_max_dx_widths']:.2f} "
            f"(over the net if ≤ {config.exit_max_dx_widths:g})"
        )
    if shot["bounce_rise_widths"] is not None:
        notes.append(
            f"bounce rise {shot['bounce_rise_widths']:.2f} "
            f"(bounce if ≥ {config.bounce_min_rise_widths:g})"
        )
    return notes


def _render_report(payload: dict[str, Any], config: ShotRulesConfig) -> str:
    seg = payload["segment"]
    summary = payload["summary"]
    lines = [
        f"# Shot classification rules v1 — {seg['id']}",
        "",
        f"Generated {payload['created_at_utc']} with `{payload['config_path']}`. "
        "Explicit geometric/temporal rules on observed ball positions only "
        "(interpolated positions are never evidence). The score is a declared "
        "heuristic in [0, 1] — mean of observation coverage, margin from the "
        "deciding threshold and agreement of secondary signals — **not a "
        "probability**. Indirect signals (player reactions, game rhythm) are not "
        "implemented and not used.",
        "",
        "## Decisions",
        "",
        "| Candidate | Window (s) | Decision | Score | Reasons | "
        "Rim-height crossing (s) | Annotation | Agrees |",
        "|---|---|---|---:|---|---:|---|---|",
    ]
    for shot in payload["shots"]:
        agrees = {True: "yes", False: "**NO**", None: "– (uncertain)"}[shot["agrees"]]
        score = "–" if shot["score"] is None else f"{shot['score']:.2f}"
        crossing = (
            "–"
            if shot["rim_height_crossing_sec"] is None
            else f"{shot['rim_height_crossing_sec']:.2f}"
        )
        lines.append(
            f"| {shot['candidate_id']} | "
            f"{shot['start_sec']:.2f}–{shot['end_sec']:.2f} | "
            f"{shot['decision']} | {score} | {', '.join(shot['reasons'])} | "
            f"{crossing} | {shot['expected']} | {agrees} |"
        )
    lines += [
        "",
        f"- Decisions: {summary['decisions']}.",
        f"- Agreement with the annotations (candidates with a non-uncertain "
        f"decision): {summary['agreeing']} of {summary['decided']}; uncertain: "
        f"{summary['uncertain']}.",
        f"- Annotated shots without any candidate: "
        f"{', '.join(summary['events_without_candidate']) or 'none'}.",
        "- Candidates without an annotated shot count as expected `not_a_shot` "
        "(the user reviewed the segment's candidates).",
        "",
        "With two real shots on one pilot segment and thresholds set on them, "
        "this checks the rules; it does not validate them.",
        "",
        "## Score components and margins",
        "",
        "| Candidate | Coverage | Margin | Agreement | Deciding measurements |",
        "|---|---:|---:|---:|---|",
    ]
    for shot in payload["shots"]:
        c = shot["score_components"] or {}
        lines.append(
            f"| {shot['candidate_id']} | {c.get('coverage', '–')} | "
            f"{c.get('margin', '–')} | {c.get('agreement', '–')} | "
            f"{'; '.join(_sensitivity(shot, config))} |"
        )
    return "\n".join(lines) + "\n"


def run_shot_rules(
    candidates_path: str | Path,
    hoop_track_path: str | Path,
    ball_tracks_path: str | Path,
    output_directory: str | Path,
    *,
    config_path: str | Path,
    ground_truth_path: str | Path | None,
    write_clips: bool = True,
    progress: Callable[[str], None] | None = None,
) -> Path:
    destination = Path(output_directory)
    if destination.exists():
        raise ShotRulesError(
            f"Output already exists; refusing to overwrite: '{destination}'."
        )
    config = load_shot_rules_config(config_path)
    candidates_file = Path(candidates_path)
    hoop_file, ball_file = Path(hoop_track_path), Path(ball_tracks_path)
    candidates = load_json_file(candidates_file, "candidates")
    for path, key in (
        (hoop_file, "hoop_track_sha256"),
        (ball_file, "ball_tracks_sha256"),
    ):
        if sha256_file(path) != candidates["inputs"][key]:
            raise ShotRulesError(
                f"'{path}' is not the file the candidates were computed from."
            )
    hoop, ball = (
        load_json_file(hoop_file, "hoop track"),
        load_json_file(ball_file, "ball tracks"),
    )
    states = join_tracks(hoop, ball)
    segment = candidates["segment"]
    source = ball["inputs"]["source_video"]
    gt_path = None if ground_truth_path is None else Path(ground_truth_path)
    events, gt_sha = annotated_events(gt_path, source["id"], segment["id"])
    match = match_ground_truth(
        candidates["candidates"], events, candidates["config"]["match_tolerance_sec"]
    )

    offsets = {f["decode_index"]: f["offset_widths"] for f in candidates["frames"]}
    shots: list[dict[str, Any]] = []
    for candidate in candidates["candidates"]:
        samples = [
            Sample(
                time_sec=s.time_sec,
                status=s.ball_status,
                offset=None
                if offsets.get(s.decode_index) is None
                else tuple(offsets[s.decode_index]),  # type: ignore[arg-type]
            )
            for s in states
            if candidate["start_sec"] <= s.time_sec < candidate["end_sec"]
        ]
        decision = classify(samples, config)
        expected = _expected(match, candidate["candidate_id"])
        shots.append(
            {
                "candidate_id": candidate["candidate_id"],
                "start_sec": candidate["start_sec"],
                "end_sec": candidate["end_sec"],
                "hoop_side": candidate["hoop_side"],
                **decision,
                "expected": expected,
                "agrees": _agrees(decision["decision"], expected),
            }
        )
    decided = [s for s in shots if s["agrees"] is not None]
    summary = {
        "candidates": len(shots),
        "decisions": dict(Counter(s["decision"] for s in shots)),
        "decided": len(decided),
        "agreeing": sum(1 for s in decided if s["agrees"]),
        "uncertain": len(shots) - len(decided),
        "events_without_candidate": [
            row["event_id"] for row in match["events"] if not row["candidates"]
        ],
    }
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "config_path": str(config_path),
        "config": config.model_dump(mode="json"),
        "score_definition": "mean(coverage, margin, agreement); heuristic, "
        "not a probability",
        "inputs": {
            "candidates_path": candidates_file.as_posix(),
            "candidates_sha256": sha256_file(candidates_file),
            "hoop_track_path": hoop_file.as_posix(),
            "ball_tracks_path": ball_file.as_posix(),
            "ground_truth_path": None if gt_sha is None else gt_path.as_posix(),  # type: ignore[union-attr]
            "ground_truth_sha256": gt_sha,
            "source_video": source,
        },
        "segment": segment,
        "summary": summary,
        "ground_truth_match": match,
        "shots": shots,
    }

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    try:
        if write_clips:
            if progress is not None:
                progress(f"rendering {len(shots)} clips")
            titles = {
                s["candidate_id"]: (
                    f"{s['decision'].upper()}"
                    + ("" if s["score"] is None else f"  score {s['score']:.2f}")
                    + f"  [{', '.join(s['reasons'])}]"
                )
                for s in shots
            }
            clips = render_candidate_clips(
                Path(source["path"]),
                (source["frame_width_px"], source["frame_height_px"]),
                states,
                {
                    "candidates": candidates["candidates"],
                    "frames": candidates["frames"],
                },
                config.clip_width_px,
                staging / "clips",
                titles=titles,
            )
            for shot, clip in zip(shots, clips, strict=True):
                shot["clip"] = clip
        atomic_write_text(staging / "shots.json", json.dumps(payload, indent=1) + "\n")
        atomic_write_text(staging / "report.md", _render_report(payload, config))
        os.replace(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination
