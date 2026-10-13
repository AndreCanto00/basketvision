"""``basketvision evaluate``: compare ``events.json`` with the ground truth.

Writes ``evaluation.json`` at the requested path and ``evaluation.md`` next to
it. There is no pass/fail threshold: the first run is a baseline.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, ValidationError

from basketvision.annotation.schema import GroundTruthManifest, Observability
from basketvision.config import ConfigError, StrictConfig
from basketvision.errors import BasketVisionError
from basketvision.evaluation.metrics import (
    GtEvent,
    PredEvent,
    SegmentInfo,
    evaluate,
)
from basketvision.events.schema import EventsManifest
from basketvision.utils.files import atomic_write_text, sha256_file

DEFAULT_EVALUATION_CONFIG = Path("configs/evaluation.yaml")

MATCHING_STRATEGY = (
    "Only segments with a completed annotation review are evaluated. Predicted "
    "and annotated events are compared on anchor_sec. Pairs within the tolerance "
    "are assigned 1:1 by an optimal assignment (Hungarian algorithm) that first "
    "maximizes the number of matches and then minimizes the total absolute time "
    "error; no event is matched twice. Made metrics use predicted 'made' against "
    "annotated evaluable 'made'; a predicted 'made' left unmatched but within "
    "tolerance of an annotated 'uncertain' or 'not_evaluable' event is ignored "
    "(neither TP nor FP). Predicted 'missed'/'uncertain' are never made "
    "predictions. The confusion summary matches all annotated events with all "
    "predicted events the same way. Undefined ratios are null with an "
    "explanation."
)


class EvaluationConfig(StrictConfig):
    schema_version: Literal["1.0"]
    match_tolerance_sec: float = Field(gt=0)


class EvaluationError(BasketVisionError):
    """Raised when the evaluation cannot run on the given inputs."""


def load_evaluation_config(path: str | Path) -> EvaluationConfig:
    config_path = Path(path)
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        return EvaluationConfig.model_validate(payload)
    except OSError as exc:
        raise ConfigError(f"Unable to read '{config_path}': {exc}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(f"Invalid evaluation config '{config_path}': {exc}") from exc


def _fmt(metric: dict[str, Any]) -> str:
    if metric["value"] is None:
        return f"null ({metric['explanation']})"
    return f"{metric['value']:.3f}"


def _sec(value: float | None) -> str:
    return "–" if value is None else f"{value:.3f}"


def _made_row(name: str, m: dict[str, Any]) -> str:
    if "tp" not in m:
        return f"| {name} | – | – | – | – | – | – | – | – | {m['explanation']} |"
    return (
        f"| {name} | {m['annotated_made']} | {m['tp']} | {m['fp']} | {m['fn']} | "
        f"{_fmt(m['precision'])} | {_fmt(m['recall'])} | {_fmt(m['f1'])} | "
        f"{_fmt(m['fp_per_minute'])} | {m['evaluated_minutes']:.2f} min |"
    )


def render_report(payload: dict[str, Any]) -> str:
    result = payload["result"]
    made = result["made"]
    tol = payload["config"]["match_tolerance_sec"]
    lines = [
        "# Evaluation",
        "",
        f"Generated {payload['created_at_utc']}. Predictions "
        f"`{payload['inputs']['pred_path']}`, ground truth "
        f"`{payload['inputs']['ground_truth_path']}`, tolerance {tol:g} s. "
        "Baseline: no pass/fail threshold.",
        "",
        f"**Sample size: {made['annotated_made']} annotated made shot(s) in "
        f"{len(result['evaluated_segments'])} evaluated segment(s).** With so few "
        "events every ratio below is an anecdote, not an estimate.",
        "",
        "## Made shots",
        "",
        "| Scope | Annotated made | TP | FP | FN | Precision | Recall | F1 | FP/min | "
        "Time |",
        "|---|---:|---:|---:|---:|---|---|---|---|---:|",
        _made_row("all evaluated", made),
    ]
    for difficulty, m in result["per_difficulty"].items():
        lines.append(_made_row(f"{difficulty} ({m['segments']} seg.)", m))
    for m in result["per_segment"]:
        lines.append(_made_row(f"{m['segment_id']} ({m['difficulty']})", m))
    te = made["time_error_sec"]
    lines += [
        "",
        f"Time error on matched made shots (prediction − annotation): n={te['n']}, "
        f"mean signed {te['mean_signed']}, mean |e| {te['mean_absolute']}, "
        f"median |e| {te['median_absolute']}, max |e| {te['max_absolute']} s"
        + (f" — {te['explanation']}" if te["explanation"] else "")
        + ". Annotations are at whole seconds, so sub-second errors are within "
        "annotation resolution.",
        "",
        "## Errors and matches (timestamps in source seconds)",
        "",
        "| Kind | Prediction | Annotation | Pred (s) | Annotation (s) | Error (s) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for m in made["matches"]:
        lines.append(
            f"| TP | {m['pred_event_id']} | {m['annotation_event_id']} | "
            f"{m['pred_sec']:.3f} | {m['annotation_sec']:.3f} | {m['error_sec']:+.3f} |"
        )
    for m in made["false_positives"]:
        lines.append(f"| FP | {m['pred_event_id']} | – | {m['pred_sec']:.3f} | – | – |")
    for m in made["false_negatives"]:
        lines.append(
            f"| FN | – | {m['annotation_event_id']} | – | "
            f"{m['annotation_sec']:.3f} | – |"
        )
    for m in made["ignored_predictions"]:
        lines.append(
            f"| ignored | {m['pred_event_id']} | {m['annotation_event_id']} "
            "(uncertain / not evaluable) | | | |"
        )
    if not (made["matches"] or made["false_positives"] or made["false_negatives"]):
        lines.append("| – | – | – | – | – | – |")
    table = result["confusion"]["table"]
    statuses = ["made", "missed", "uncertain", "none"]
    lines += [
        "",
        "## Confusion summary (all statuses, complete segments only)",
        "",
        "| Annotated ↓ / Predicted → | " + " | ".join(statuses) + " |",
        "|---|" + "---:|" * len(statuses),
    ]
    for label, row in table.items():
        lines.append(f"| {label} | " + " | ".join(str(row[s]) for s in statuses) + " |")
    lines += [
        "",
        "| Annotation | Label | Annotation (s) | Prediction | Status | Pred (s) |",
        "|---|---|---:|---|---|---:|",
    ]
    for r in result["confusion"]["rows"]:
        lines.append(
            f"| {r['annotation_event_id'] or '–'} | {r['annotation_label']} | "
            f"{_sec(r['annotation_sec'])} | {r['pred_event_id'] or '–'} | "
            f"{r['pred_status']} | {_sec(r['pred_sec'])} |"
        )
    outside = result["predictions_outside_evaluated_segments"]
    lines += [
        "",
        f"Predictions outside evaluated segments (not counted): {len(outside)}. "
        f"Segments not evaluated (review incomplete): "
        f"{', '.join(result['not_evaluated_segments']) or 'none'}.",
        "",
        "## Matching strategy",
        "",
        payload["matching_strategy"],
    ]
    return "\n".join(lines) + "\n"


def run_evaluation(
    pred_path: str | Path,
    ground_truth_path: str | Path,
    output_path: str | Path,
    *,
    config_path: str | Path = DEFAULT_EVALUATION_CONFIG,
) -> Path:
    out = Path(output_path)
    report_path = out.with_suffix(".md")
    for path in (out, report_path):
        if path.exists():
            raise EvaluationError(
                f"Output already exists; refusing to overwrite: '{path}'."
            )
    config = load_evaluation_config(config_path)
    pred_file, gt_file = Path(pred_path), Path(ground_truth_path)
    try:
        events = EventsManifest.model_validate_json(pred_file.read_text("utf-8"))
        truth = GroundTruthManifest.model_validate_json(gt_file.read_text("utf-8"))
    except (OSError, ValidationError) as exc:
        raise EvaluationError(f"Unable to load the inputs: {exc}") from exc
    if events.source_video.id != truth.source_video.id:
        raise EvaluationError("Predictions and ground truth are for different videos.")

    completed = {r.segment_id for r in truth.segment_reviews if r.completed}
    segments = [
        SegmentInfo(s.id, s.start_sec, s.end_sec, s.difficulty.value, s.id in completed)
        for s in truth.segments
    ]
    annotated = [
        GtEvent(
            event_id=a.event_id,
            segment_id=a.segment_id,
            label=a.label.value,
            time_sec=a.anchor_sec,
            evaluable=a.observability is Observability.EVALUABLE,
        )
        for a in truth.annotations
    ]
    predicted = [
        PredEvent(event_id=e.id, status=e.status.value, time_sec=e.anchor_sec)
        for e in events.events
    ]
    payload = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "config_path": str(config_path),
        "config": config.model_dump(mode="json"),
        "inputs": {
            "pred_path": pred_file.as_posix(),
            "pred_sha256": sha256_file(pred_file),
            "pred_run_id": events.run.id,
            "ground_truth_path": gt_file.as_posix(),
            "ground_truth_sha256": sha256_file(gt_file),
            "source_video_id": truth.source_video.id,
        },
        "matching_strategy": MATCHING_STRATEGY,
        "time_reference": "anchor_sec on both sides",
        "result": evaluate(predicted, annotated, segments, config.match_tolerance_sec),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out, json.dumps(payload, indent=1) + "\n")
    atomic_write_text(report_path, render_report(payload))
    return out
