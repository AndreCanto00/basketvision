"""End-to-end run of one segment (TASK 022).

Chains the stage functions in order, each into its own numbered directory
under the run directory:

``01_hoop_track`` → ``02_ball_detect`` → ``03_ball_track`` →
``04_identity_features`` → ``05_player_identities`` → ``06_candidates`` →
``07_shots`` → ``08_shooters`` → ``09_events`` → ``10_evaluation`` (only with
a ground truth) → ``11_clips`` → ``12_montage`` → ``13_debug``.

The player stages (04, 05, 08; TASK 030) run only with a player list and its
enrolment (the user's confirmation, TASK 027); they reuse the detections of
``02_ball_detect`` (the detector keeps the player and number classes, D043).
Without them ``events.json`` is schema 1.0 with no shooters.

Resume is per stage: a stage whose result file exists is skipped, and a stage
directory left without its result (an interrupted stage) is renamed to
``<name>.failed-<UTC time>`` and recomputed. Downstream stages verify their
inputs by SHA-256, so a stale upstream result is refused rather than mixed.
``pipeline.json`` lists what ran, what was reused and the outputs.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from basketvision.config import Device, load_models_config
from basketvision.errors import BasketVisionError
from basketvision.evaluation.run import DEFAULT_EVALUATION_CONFIG
from basketvision.events.fusion import DEFAULT_EVENT_FUSION_CONFIG
from basketvision.events.shot_candidates import DEFAULT_SHOT_CANDIDATES_CONFIG
from basketvision.events.shot_rules import DEFAULT_SHOT_RULES_CONFIG
from basketvision.export.clips import DEFAULT_CLIPS_CONFIG
from basketvision.export.montage import DEFAULT_MONTAGE_CONFIG
from basketvision.tracking.ball_config import DEFAULT_BALL_TRACKING_CONFIG
from basketvision.tracking.hoop_propagation import DEFAULT_HOOP_TRACKING_CONFIG
from basketvision.utils.files import atomic_write_text


class PipelineError(BasketVisionError):
    """Raised when the end-to-end run cannot start or a stage fails."""


@dataclass(frozen=True)
class PipelineInputs:
    source_video: Path
    segments: Path
    segment_id: str
    hoop_rois: Path
    ground_truth: Path | None
    ball_config: Path = DEFAULT_BALL_TRACKING_CONFIG
    # Directory holding the other stage configurations (hoop_tracking.yaml,
    # shot_candidates.yaml, ...), named as in configs/.
    config_dir: Path = Path("configs")
    device: Device | None = None
    include_missed: bool = True
    videos: bool = True
    debug_width_px: int = 1280
    # Player stages (TASK 030): the enrolment directory of `players enrol` and
    # the user-confirmed player list bound to it. Both or neither.
    enrolment: Path | None = None
    player_list: Path | None = None

    @property
    def players(self) -> bool:
        return self.enrolment is not None and self.player_list is not None


@dataclass(frozen=True)
class Stage:
    directory: str
    result: str  # file inside the directory that marks the stage complete
    run: Callable[[Path], Any]


def _stages(inputs: PipelineInputs, run_dir: Path, log: Callable[[str], None]):
    hoop = run_dir / "01_hoop_track" / "hoop_track.json"
    detections = run_dir / "02_ball_detect" / "segment_detections.json"
    ball = run_dir / "03_ball_track" / "ball_tracks.json"
    features = run_dir / "04_identity_features"
    identities = run_dir / "05_player_identities"
    candidates = run_dir / "06_candidates" / "candidates.json"
    shots = run_dir / "07_shots" / "shots.json"
    shooters = run_dir / "08_shooters" / "shooters.json"
    events = run_dir / "09_events" / "events.json"
    gt = inputs.ground_truth

    def cfg(default: Path) -> Path:
        return inputs.config_dir / default.name

    def hoop_track(out: Path) -> Any:
        from basketvision.tracking.hoop_track_run import run_hoop_track

        return run_hoop_track(
            inputs.hoop_rois, inputs.segments, inputs.segment_id, out,
            config_path=cfg(DEFAULT_HOOP_TRACKING_CONFIG), write_video=inputs.videos,
            progress=log,
        )  # fmt: skip

    def ball_detect(out: Path) -> Any:
        from basketvision.models.registry import build_detector
        from basketvision.tracking.ball_config import load_ball_tracking_config
        from basketvision.tracking.segment_detect import detect_segment

        config = load_ball_tracking_config(inputs.ball_config).detection
        models = load_models_config(config.models_config)
        detector = build_detector(models, config.model, device=inputs.device)
        return detect_segment(
            detector, inputs.source_video, inputs.segments, inputs.segment_id, out,
            content_roi=config.content_roi, camera_downscale=config.camera_downscale,
            progress=log,
        )  # fmt: skip

    def ball_track(out: Path) -> Any:
        from basketvision.tracking.ball_track_run import run_ball_track

        return run_ball_track(
            detections, out, config_path=inputs.ball_config, ground_truth_path=gt,
            write_video=inputs.videos, progress=log,
        )  # fmt: skip

    def identity_features(out: Path) -> Any:
        from basketvision.players.identity_track_run import run_identity_features

        return run_identity_features(
            cfg(Path("identity_tracking.yaml")), detections, inputs.source_video, out,
            progress=log,
        )  # fmt: skip

    def player_identities(out: Path) -> Any:
        from basketvision.players.identity_track_run import run_identity_tracking

        assert inputs.enrolment is not None and inputs.player_list is not None
        return run_identity_tracking(
            cfg(Path("identity_tracking.yaml")), features, inputs.enrolment,
            inputs.player_list, inputs.source_video, out, ground_truth=gt,
            video=inputs.videos, progress=log,
        )  # fmt: skip

    def shooter_attribution(out: Path) -> Any:
        from basketvision.players.shooter_run import run_shooter_attribution

        return run_shooter_attribution(
            cfg(Path("shooter_attribution.yaml")), shots, ball, identities,
            inputs.source_video, out, ground_truth=gt, progress=log,
        )  # fmt: skip

    def shot_candidates(out: Path) -> Any:
        from basketvision.events.shot_candidates_run import run_shot_candidates

        return run_shot_candidates(
            hoop, ball, out, config_path=cfg(DEFAULT_SHOT_CANDIDATES_CONFIG),
            ground_truth_path=gt, write_clips=inputs.videos, progress=log,
        )  # fmt: skip

    def shot_rules(out: Path) -> Any:
        from basketvision.events.shot_rules_run import run_shot_rules

        return run_shot_rules(
            candidates, hoop, ball, out, config_path=cfg(DEFAULT_SHOT_RULES_CONFIG),
            ground_truth_path=gt, write_clips=inputs.videos, progress=log,
        )  # fmt: skip

    def fuse(out: Path) -> Any:
        from basketvision.events.fusion_run import run_event_fusion

        return run_event_fusion(
            [shots], out, config_path=cfg(DEFAULT_EVENT_FUSION_CONFIG),
            shooters_path=shooters if inputs.players else None,
        )  # fmt: skip

    def evaluate(out: Path) -> Any:
        from basketvision.evaluation.run import run_evaluation

        assert gt is not None
        out.mkdir(parents=True)
        return run_evaluation(
            events,
            gt,
            out / "evaluation.json",
            config_path=cfg(DEFAULT_EVALUATION_CONFIG),
        )

    def clips(out: Path) -> Any:
        from basketvision.export.clips import export_clips

        return export_clips(
            events, out, config_path=cfg(DEFAULT_CLIPS_CONFIG),
            include_missed=inputs.include_missed, source_path=inputs.source_video,
        )  # fmt: skip

    def montage(out: Path) -> Any:
        from basketvision.export.montage import build_montage

        return build_montage(
            events, out, config_path=cfg(DEFAULT_MONTAGE_CONFIG),
            source_path=inputs.source_video,
        )  # fmt: skip

    def debug(out: Path) -> Any:
        from basketvision.export.debug_video import render_debug_videos

        return render_debug_videos(
            events, out, width_px=inputs.debug_width_px, progress=log
        )

    stages = [
        Stage("01_hoop_track", "hoop_track.json", hoop_track),
        Stage("02_ball_detect", "segment_detections.json", ball_detect),
        Stage("03_ball_track", "ball_tracks.json", ball_track),
    ]
    if inputs.players:
        stages += [
            Stage("04_identity_features", "features.json", identity_features),
            Stage("05_player_identities", "identities.json", player_identities),
        ]
    stages += [
        Stage("06_candidates", "candidates.json", shot_candidates),
        Stage("07_shots", "shots.json", shot_rules),
    ]
    if inputs.players:
        stages.append(Stage("08_shooters", "shooters.json", shooter_attribution))
    stages.append(Stage("09_events", "events.json", fuse))
    if gt is not None:
        stages.append(Stage("10_evaluation", "evaluation.json", evaluate))
    stages += [
        Stage("11_clips", "clips_manifest.json", clips),
        Stage("12_montage", "montage_manifest.json", montage),
    ]
    if inputs.videos:
        stages.append(Stage("13_debug", "debug_manifest.json", debug))
    return stages


def _stderr(message: str) -> None:
    print(message, file=sys.stderr)


def run_pipeline(
    inputs: PipelineInputs,
    run_dir: str | Path,
    *,
    progress: Callable[[str], None] = _stderr,
) -> Path:
    """Run (or resume) every stage; return the path of ``pipeline.json``."""
    run_dir = Path(run_dir)
    for label, path in (
        ("source video", inputs.source_video),
        ("segments", inputs.segments),
        ("hoop ROIs", inputs.hoop_rois),
        ("ball tracking config", inputs.ball_config),
    ):
        if not path.is_file():
            raise PipelineError(f"{label} '{path}' does not exist")
    if (inputs.enrolment is None) != (inputs.player_list is None):
        raise PipelineError("the player stages need both --enrolment and --player-list")
    if inputs.players:
        assert inputs.enrolment is not None and inputs.player_list is not None
        if not (inputs.enrolment / "enrolment.json").is_file():
            raise PipelineError(f"enrolment '{inputs.enrolment}' has no enrolment.json")
        if not inputs.player_list.is_file():
            raise PipelineError(f"player list '{inputs.player_list}' does not exist")
    if inputs.ground_truth is not None and not inputs.ground_truth.is_file():
        raise PipelineError(
            f"ground truth '{inputs.ground_truth}' does not exist "
            "(pass --no-ground-truth to skip the evaluation)"
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    report: list[dict[str, Any]] = []
    for stage in _stages(inputs, run_dir, progress):
        out = run_dir / stage.directory
        result = out / stage.result
        if result.is_file():
            progress(f"[{stage.directory}] done earlier, reused")
            report.append({"stage": stage.directory, "status": "reused"})
            continue
        if out.exists():
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            aside = out.with_name(f"{out.name}.failed-{stamp}")
            out.rename(aside)
            progress(f"[{stage.directory}] incomplete result moved to {aside.name}")
        progress(f"[{stage.directory}] running")
        started = datetime.now(UTC)
        try:
            stage.run(out)
        except BasketVisionError as exc:
            raise PipelineError(
                f"stage {stage.directory} failed: {exc}. Fix the cause and run the "
                "same command again; completed stages are reused."
            ) from exc
        if not result.is_file():
            raise PipelineError(f"stage {stage.directory} wrote no '{stage.result}'")
        seconds = (datetime.now(UTC) - started).total_seconds()
        report.append(
            {"stage": stage.directory, "status": "ran", "seconds": round(seconds, 1)}
        )
    summary = {
        "schema_version": "1.0",
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "inputs": {
            "source_video": str(inputs.source_video),
            "segments": str(inputs.segments),
            "segment_id": inputs.segment_id,
            "hoop_rois": str(inputs.hoop_rois),
            "ground_truth": None
            if inputs.ground_truth is None
            else str(inputs.ground_truth),
            "ball_config": str(inputs.ball_config),
            "enrolment": None if inputs.enrolment is None else str(inputs.enrolment),
            "player_list": None
            if inputs.player_list is None
            else str(inputs.player_list),
        },
        "stages": report,
        "outputs": {
            "events": "09_events/events.json",
            "evaluation": None
            if inputs.ground_truth is None
            else "10_evaluation/evaluation.md",
            "shooters": "08_shooters/report.md" if inputs.players else None,
            "highlights": "12_montage/highlights.mp4",
            "clips": "11_clips",
        },
    }
    return atomic_write_text(
        run_dir / "pipeline.json", json.dumps(summary, indent=2) + "\n"
    )


__all__ = ["PipelineError", "PipelineInputs", "run_pipeline"]
