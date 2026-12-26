"""Command-line entry point for BasketVision."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from basketvision import __version__
from basketvision.config import DEFAULT_MODELS_CONFIG, Device, load_models_config
from basketvision.errors import BasketVisionError
from basketvision.utils.logging import configure_logging
from basketvision.video.metadata import (
    inspect_video,
    write_video_report,
)
from basketvision.video.sampling import sample_frames
from basketvision.video.segments import ExtractionMode, extract_segments


def _inspect_command(args: argparse.Namespace) -> int:
    report = inspect_video(args.input)
    destination = write_video_report(report, args.out)
    print(destination)
    return 0


def _frames_command(args: argparse.Namespace) -> int:
    manifest = sample_frames(args.input, args.out, every_sec=args.every_sec)
    print(manifest)
    return 0


def _extract_command(args: argparse.Namespace) -> int:
    manifest = extract_segments(
        args.input,
        args.segments,
        args.out,
        mode=args.mode,
    )
    print(manifest)
    return 0


def _models_list_command(args: argparse.Namespace) -> int:
    from basketvision.models.cache import cache_status

    config = load_models_config(args.config)
    for key, entry in sorted(config.models.items()):
        marker = "*" if key == config.active_detector else " "
        approval = "approved" if entry.approved else "NOT-APPROVED"
        status = cache_status(config.cache_dir, key, entry)
        print(
            f"{marker} {key}\t{entry.adapter}:{entry.variant}@{entry.revision}\t"
            f"{approval}\tweights={entry.license.weights}\tcache={status}"
        )
    for key, encoder in sorted(config.encoders.items()):
        approval = "approved" if encoder.approved else "NOT-APPROVED"
        status = cache_status(config.cache_dir, key, encoder)
        print(
            f"  {key}\tencoder:{encoder.variant}@{encoder.revision}\t"
            f"{approval}\tweights={encoder.license.weights}\tcache={status}"
        )
    return 0


def _models_fetch_command(args: argparse.Namespace) -> int:
    from basketvision.models.cache import fetch_weights

    config = load_models_config(args.config)
    if args.model in config.encoders:
        encoder = config.encoder(args.model)
        path = fetch_weights(
            config.cache_dir, args.model, encoder, accept_license=args.accept_license
        )
        print(path)
        return 0
    key, entry = config.entry(args.model)
    if entry.adapter == "roboflow_inference":
        from basketvision.models.roboflow_fetch import fetch_roboflow_package

        path = fetch_roboflow_package(
            config.cache_dir, key, entry, accept_license=args.accept_license
        )
    else:
        path = fetch_weights(
            config.cache_dir, key, entry, accept_license=args.accept_license
        )
    print(path)
    return 0


def _models_predict_command(args: argparse.Namespace) -> int:
    from basketvision.models.registry import build_detector
    from basketvision.models.run import predict_frames

    config = load_models_config(args.config)
    device = Device(args.device) if args.device else None
    detector = build_detector(config, args.model, device=device)
    output = predict_frames(
        detector,
        args.frames_manifest,
        args.out,
        write_overlays=not args.no_overlays,
        roi=args.roi,
    )
    print(output)
    return 0


def _models_benchmark_command(args: argparse.Namespace) -> int:
    from basketvision.models.benchmark import run_benchmark

    print(run_benchmark(args.config, args.out))
    return 0


def _hoop_render_command(args: argparse.Namespace) -> int:
    from pydantic import ValidationError

    from basketvision.annotation.hoop import HoopRoiManifest, HoopRoiStorageError
    from basketvision.annotation.hoop_render import render_hoop_check
    from basketvision.annotation.storage import load_manifest

    try:
        rois = HoopRoiManifest.model_validate_json(
            args.rois.read_text(encoding="utf-8")
        )
    except (OSError, ValidationError) as exc:
        raise HoopRoiStorageError(f"Unable to load hoop ROIs: {exc}") from exc
    selection = load_manifest(args.segments, rois.source_video)
    print(
        render_hoop_check(rois, selection, args.segment, args.out, width_px=args.width)
    )
    return 0


def _hoop_track_command(args: argparse.Namespace) -> int:
    from basketvision.tracking.hoop_track_run import run_hoop_track

    print(
        run_hoop_track(
            args.rois,
            args.segments,
            args.segment,
            args.out,
            config_path=args.config,
            write_video=not args.no_video,
            progress=lambda message: print(message, file=sys.stderr),
        )
    )
    return 0


def _ball_detect_command(args: argparse.Namespace) -> int:
    from basketvision.models.registry import build_detector
    from basketvision.tracking.ball_config import load_ball_tracking_config
    from basketvision.tracking.segment_detect import detect_segment

    config = load_ball_tracking_config(args.config).detection
    detector = build_detector(
        load_models_config(config.models_config),
        config.model,
        device=Device(args.device) if args.device else None,
    )
    print(
        detect_segment(
            detector,
            args.input,
            args.segments,
            args.segment,
            args.out,
            content_roi=config.content_roi,
            camera_downscale=config.camera_downscale,
            progress=lambda message: print(message, file=sys.stderr),
        )
    )
    return 0


def _players_probe_command(args: argparse.Namespace) -> int:
    from basketvision.models.registry import build_detector
    from basketvision.players.probe import load_player_probe_config
    from basketvision.players.probe_run import run_player_probe

    config = load_player_probe_config(args.config).detection
    detector = build_detector(
        load_models_config(config.models_config),
        config.model,
        device=Device(args.device) if args.device else None,
        min_detection_confidence=config.min_detection_confidence,
        classes=tuple(config.classes),
    )
    print(
        run_player_probe(
            detector,
            args.config,
            args.input,
            args.out,
            progress=lambda message: print(message, file=sys.stderr),
        )
    )
    return 0


def _players_sample_crops_command(args: argparse.Namespace) -> int:
    from basketvision.players.crops import write_team_crops

    print(
        write_team_crops(
            args.probe,
            args.input,
            args.labels,
            count=args.count,
            min_confidence=args.min_confidence,
        )
    )
    return 0


def _players_sample_number_crops_command(args: argparse.Namespace) -> int:
    from basketvision.players.crops import write_number_crops

    print(
        write_number_crops(
            args.probe,
            args.input,
            args.labels,
            count=args.count,
            min_confidence=args.min_confidence,
        )
    )
    return 0


def _players_read_numbers_command(args: argparse.Namespace) -> int:
    from basketvision.players.numbers_run import run_number_reading

    print(
        run_number_reading(
            args.config,
            args.labels,
            args.probe,
            args.input,
            args.out,
            tracks_path=args.tracks,
            progress=lambda message: print(message, file=sys.stderr),
        )
    )
    return 0


def _players_enrol_command(args: argparse.Namespace) -> int:
    from basketvision.players.identity_run import run_player_enrolment

    print(
        run_player_enrolment(
            args.config,
            args.probe,
            args.tracks,
            args.input,
            args.out,
            progress=lambda message: print(message, file=sys.stderr),
        )
    )
    return 0


def _players_sample_identity_crops_command(args: argparse.Namespace) -> int:
    from basketvision.players.crops import write_identity_crops

    print(
        write_identity_crops(
            args.probe,
            args.input,
            args.labels,
            span_sec=(args.start, args.end),
            count=args.count,
            min_confidence=args.min_confidence,
        )
    )
    return 0


def _players_identify_command(args: argparse.Namespace) -> int:
    from basketvision.players.identity_assign import run_player_identity

    print(
        run_player_identity(
            args.config,
            args.enrolment,
            args.tracks,
            args.player_list,
            args.input,
            args.out,
            crop_labels=args.crop_labels,
            ground_truth=args.ground_truth,
            video=not args.no_video,
            progress=lambda message: print(message, file=sys.stderr),
        )
    )
    return 0


def _players_identity_features_command(args: argparse.Namespace) -> int:
    from basketvision.players.identity_track_run import run_identity_features

    print(
        run_identity_features(
            args.config,
            args.probe,
            args.input,
            args.out,
            progress=lambda message: print(message, file=sys.stderr),
        )
    )
    return 0


def _players_track_identities_command(args: argparse.Namespace) -> int:
    from basketvision.players.identity_track_run import run_identity_tracking

    print(
        run_identity_tracking(
            args.config,
            args.features,
            args.enrolment,
            args.player_list,
            args.input,
            args.out,
            crop_labels=args.crop_labels,
            ground_truth=args.ground_truth,
            video=not args.no_video,
            progress=lambda message: print(message, file=sys.stderr),
        )
    )
    return 0


def _players_attribute_shooters_command(args: argparse.Namespace) -> int:
    from basketvision.players.shooter_run import run_shooter_attribution

    print(
        run_shooter_attribution(
            args.config,
            args.shots,
            args.ball_tracks,
            args.identities,
            args.input,
            args.out,
            ground_truth=args.ground_truth,
            progress=lambda message: print(message, file=sys.stderr),
        )
    )
    return 0


def _players_track_command(args: argparse.Namespace) -> int:
    from basketvision.players.tracking_run import run_player_tracking

    print(
        run_player_tracking(
            args.config,
            args.probe,
            args.input,
            args.out,
            video=not args.no_video,
            crop_labels=args.crop_labels,
            whole_video=args.whole_video,
            progress=lambda message: print(message, file=sys.stderr),
        )
    )
    return 0


def _ball_track_command(args: argparse.Namespace) -> int:
    from basketvision.tracking.ball_track_run import run_ball_track

    print(
        run_ball_track(
            args.detections,
            args.out,
            config_path=args.config,
            ground_truth_path=args.ground_truth,
            write_video=not args.no_video,
            progress=lambda message: print(message, file=sys.stderr),
        )
    )
    return 0


def _shots_candidates_command(args: argparse.Namespace) -> int:
    from basketvision.events.shot_candidates_run import run_shot_candidates

    print(
        run_shot_candidates(
            args.hoop_track,
            args.ball_tracks,
            args.out,
            config_path=args.config,
            ground_truth_path=args.ground_truth,
            write_clips=not args.no_clips,
            progress=lambda message: print(message, file=sys.stderr),
        )
    )
    return 0


def _shots_classify_command(args: argparse.Namespace) -> int:
    from basketvision.events.shot_rules_run import run_shot_rules

    print(
        run_shot_rules(
            args.candidates,
            args.hoop_track,
            args.ball_tracks,
            args.out,
            config_path=args.config,
            ground_truth_path=args.ground_truth,
            write_clips=not args.no_clips,
            progress=lambda message: print(message, file=sys.stderr),
        )
    )
    return 0


def _events_fuse_command(args: argparse.Namespace) -> int:
    from basketvision.events.fusion_run import run_event_fusion

    print(
        run_event_fusion(
            args.shots, args.out, config_path=args.config, shooters_path=args.shooters
        )
    )
    return 0


def _evaluate_command(args: argparse.Namespace) -> int:
    from basketvision.evaluation.run import run_evaluation

    print(run_evaluation(args.pred, args.gt, args.out, config_path=args.config))
    return 0


def _export_clips_command(args: argparse.Namespace) -> int:
    from basketvision.export.clips import export_clips

    print(
        export_clips(
            args.events,
            args.out,
            config_path=args.config,
            include_missed=args.include_missed,
            source_path=args.video,
        )
    )
    return 0


def _export_montage_command(args: argparse.Namespace) -> int:
    from basketvision.export.montage import build_montage

    print(
        build_montage(
            args.events, args.out, config_path=args.config, source_path=args.video
        )
    )
    return 0


def _export_debug_command(args: argparse.Namespace) -> int:
    from basketvision.export.debug_video import render_debug_videos

    print(
        render_debug_videos(
            args.events,
            args.out,
            width_px=args.width,
            progress=lambda message: print(message, file=sys.stderr),
        )
    )
    return 0


def _run_command(args: argparse.Namespace) -> int:
    from basketvision.pipeline import PipelineInputs, run_pipeline

    inputs = PipelineInputs(
        source_video=args.input,
        segments=args.segments,
        segment_id=args.segment,
        hoop_rois=args.rois,
        ground_truth=None if args.no_ground_truth else args.ground_truth,
        ball_config=args.ball_config,
        config_dir=args.config_dir,
        device=Device(args.device) if args.device else None,
        include_missed=not args.no_missed_clips,
        videos=not args.no_videos,
        enrolment=args.enrolment,
        player_list=args.player_list,
    )
    print(run_pipeline(inputs, args.out))
    return 0


def _add_run_command(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser(
        "run",
        help="end-to-end run of one segment (resumes completed stages)",
        description=(
            "Hoop track, ball detection and tracking, shot candidates, rules, "
            "events, evaluation (with a ground truth), clips, montage and debug "
            "video, each in a numbered directory under --out. Running the same "
            "command again reuses completed stages."
        ),
    )
    parser.add_argument(
        "--input", type=Path, default=Path("data/raw/game.mp4"),
        help="source video (default: data/raw/game.mp4)",
    )  # fmt: skip
    parser.add_argument(
        "--segments", type=Path, default=Path("data/annotations/segments.json"),
        help="segment selection (default: data/annotations/segments.json)",
    )  # fmt: skip
    parser.add_argument(
        "--segment", default="segment_01", help="segment ID (default: segment_01)"
    )
    parser.add_argument(
        "--rois", type=Path, default=Path("data/annotations/hoop_rois.json"),
        help="hoop keyframes (default: data/annotations/hoop_rois.json)",
    )  # fmt: skip
    parser.add_argument(
        "--ground-truth", type=Path,
        default=Path("data/annotations/ground_truth.json"),
        help="annotated shots for the evaluation "
        "(default: data/annotations/ground_truth.json)",
    )  # fmt: skip
    parser.add_argument(
        "--no-ground-truth", action="store_true",
        help="skip the evaluation and the ground-truth reports",
    )  # fmt: skip
    parser.add_argument(
        "--ball-config", type=Path, default=Path("configs/ball_tracking.yaml"),
        help="ball detector and tracking configuration "
        "(default: configs/ball_tracking.yaml, basketball model)",
    )  # fmt: skip
    parser.add_argument(
        "--config-dir", type=Path, default=Path("configs"),
        help="directory with the other stage configurations (default: configs)",
    )  # fmt: skip
    parser.add_argument(
        "--enrolment", type=Path,
        help="`players enrol` output confirmed by the player list: with "
        "--player-list, adds the player stages and the shooters (TASK 030)",
    )  # fmt: skip
    parser.add_argument(
        "--player-list", type=Path,
        help="the user-confirmed player list (data/annotations/player_list.json)",
    )  # fmt: skip
    parser.add_argument("--device", choices=["mps", "cpu"], help="override the device")
    parser.add_argument(
        "--no-missed-clips", action="store_true",
        help="do not export missed shots to debug_missed/",
    )  # fmt: skip
    parser.add_argument(
        "--no-videos", action="store_true",
        help="skip overlay videos, debug clips and the debug video",
    )  # fmt: skip
    parser.add_argument("--out", type=Path, required=True, help="run directory")
    parser.set_defaults(handler=_run_command)


def _add_export_commands(commands: argparse._SubParsersAction) -> None:
    export_parser = commands.add_parser("export", help="video exports from events")
    export_commands = export_parser.add_subparsers(dest="export_command", required=True)
    clips_parser = export_commands.add_parser(
        "clips", help="individual event clips and manifest (TASK 017)"
    )
    clips_parser.add_argument("--events", type=Path, required=True, help="events.json")
    clips_parser.add_argument(
        "--video",
        type=Path,
        help="source video (default: the path recorded in events.json)",
    )
    clips_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/clips.yaml"),
        help="clip configuration (default: configs/clips.yaml)",
    )
    clips_parser.add_argument(
        "--include-missed",
        action="store_true",
        help="debug opt-in: also export missed shots to debug_missed/",
    )
    clips_parser.add_argument(
        "--out", type=Path, required=True, help="new output directory"
    )
    clips_parser.set_defaults(handler=_export_clips_command)

    montage_parser = export_commands.add_parser(
        "montage", help="highlights montage of made events (TASK 018)"
    )
    montage_parser.add_argument(
        "--events", type=Path, required=True, help="events.json"
    )
    montage_parser.add_argument(
        "--video",
        type=Path,
        help="source video (default: the path recorded in events.json)",
    )
    montage_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/montage.yaml"),
        help="montage configuration (default: configs/montage.yaml)",
    )
    montage_parser.add_argument(
        "--out", type=Path, required=True, help="new output directory"
    )
    montage_parser.set_defaults(handler=_export_montage_command)

    debug_parser = export_commands.add_parser(
        "debug-video", help="per-segment debug overlay of a run (TASK 019)"
    )
    debug_parser.add_argument("--events", type=Path, required=True, help="events.json")
    debug_parser.add_argument(
        "--width", type=int, default=1280, help="output width in pixels"
    )
    debug_parser.add_argument(
        "--out", type=Path, required=True, help="new output directory"
    )
    debug_parser.set_defaults(handler=_export_debug_command)


def _add_evaluate_command(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser(
        "evaluate", help="match events.json against the ground truth (TASK 016)"
    )
    parser.add_argument("--pred", type=Path, required=True, help="events.json")
    parser.add_argument(
        "--gt",
        type=Path,
        default=Path("data/annotations/ground_truth.json"),
        help="ground truth (default: data/annotations/ground_truth.json)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/evaluation.yaml"),
        help="evaluation configuration (default: configs/evaluation.yaml)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="new evaluation.json path (evaluation.md is written next to it)",
    )
    parser.set_defaults(handler=_evaluate_command)


def _add_events_commands(commands: argparse._SubParsersAction) -> None:
    events_parser = commands.add_parser("events", help="final event files")
    events_commands = events_parser.add_subparsers(dest="events_command", required=True)
    fuse_parser = events_commands.add_parser(
        "fuse", help="validated, de-duplicated events.json (TASK 015)"
    )
    fuse_parser.add_argument(
        "--shots",
        type=Path,
        action="append",
        required=True,
        help="shots.json from 'shots classify' (repeat for several segments)",
    )
    fuse_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/event_fusion.yaml"),
        help="fusion configuration (default: configs/event_fusion.yaml)",
    )
    fuse_parser.add_argument(
        "--out", type=Path, required=True, help="new output directory"
    )
    fuse_parser.add_argument(
        "--shooters",
        type=Path,
        help="shooters.json of `players attribute-shooters`: events schema 1.1",
    )
    fuse_parser.set_defaults(handler=_events_fuse_command)


def _add_shots_commands(commands: argparse._SubParsersAction) -> None:
    shots_parser = commands.add_parser("shots", help="shot candidates and events")
    shots_commands = shots_parser.add_subparsers(dest="shots_command", required=True)
    candidates_parser = shots_commands.add_parser(
        "candidates",
        help="recall-oriented candidate shot windows from ball-hoop geometry "
        "(TASK 013)",
    )
    candidates_parser.add_argument(
        "--hoop-track", type=Path, required=True, help="hoop_track.json (TASK 011)"
    )
    candidates_parser.add_argument(
        "--ball-tracks", type=Path, required=True, help="ball_tracks.json (TASK 012)"
    )
    candidates_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/shot_candidates.yaml"),
        help="candidate configuration (default: configs/shot_candidates.yaml)",
    )
    candidates_parser.add_argument(
        "--ground-truth",
        type=Path,
        default=Path("data/annotations/ground_truth.json"),
        help="annotated shots for the coverage report (skipped if absent)",
    )
    candidates_parser.add_argument(
        "--out", type=Path, required=True, help="new output directory"
    )
    candidates_parser.add_argument(
        "--no-clips", action="store_true", help="skip the per-candidate clips"
    )
    candidates_parser.set_defaults(handler=_shots_candidates_command)

    classify_parser = shots_commands.add_parser(
        "classify",
        help="explicit made/missed/uncertain/not_a_shot rules on the candidates "
        "(TASK 014)",
    )
    classify_parser.add_argument(
        "--candidates", type=Path, required=True, help="candidates.json (TASK 013)"
    )
    classify_parser.add_argument(
        "--hoop-track", type=Path, required=True, help="hoop_track.json (TASK 011)"
    )
    classify_parser.add_argument(
        "--ball-tracks", type=Path, required=True, help="ball_tracks.json (TASK 012)"
    )
    classify_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/shot_rules.yaml"),
        help="rules configuration (default: configs/shot_rules.yaml)",
    )
    classify_parser.add_argument(
        "--ground-truth",
        type=Path,
        default=Path("data/annotations/ground_truth.json"),
        help="annotated shots for the comparison (skipped if absent)",
    )
    classify_parser.add_argument(
        "--out", type=Path, required=True, help="new output directory"
    )
    classify_parser.add_argument(
        "--no-clips", action="store_true", help="skip the debug clips"
    )
    classify_parser.set_defaults(handler=_shots_classify_command)


def _add_players_commands(commands: argparse._SubParsersAction) -> None:
    players_parser = commands.add_parser(
        "players", help="players, teams and jersey numbers (extension)"
    )
    players_commands = players_parser.add_subparsers(
        dest="players_command", required=True
    )
    probe_parser = players_commands.add_parser(
        "probe",
        help="label-free player and jersey-number feasibility probe (TASK 024)",
    )
    probe_parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/game.mp4"),
        help="source video (default: data/raw/game.mp4)",
    )
    probe_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/player_probe.yaml"),
        help="probe configuration (default: configs/player_probe.yaml)",
    )
    probe_parser.add_argument(
        "--device", choices=[d.value for d in Device], help="override the device"
    )
    probe_parser.add_argument(
        "--out", type=Path, required=True, help="new output directory"
    )
    probe_parser.set_defaults(handler=_players_probe_command)
    crops_parser = players_commands.add_parser(
        "sample-crops",
        help="sample player crops from a probe for team labelling (TASK 025)",
    )
    crops_parser.add_argument(
        "--probe", type=Path, required=True, help="player_probe.json (TASK 024)"
    )
    crops_parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/game.mp4"),
        help="source video (default: data/raw/game.mp4)",
    )
    crops_parser.add_argument(
        "--labels",
        type=Path,
        default=Path("data/annotations/team_crop_labels.json"),
        help="new labels file; crops go to a directory named after it",
    )
    crops_parser.add_argument("--count", type=int, default=300)
    crops_parser.add_argument("--min-confidence", type=float, default=0.3)
    crops_parser.set_defaults(handler=_players_sample_crops_command)
    track_parser = players_commands.add_parser(
        "track", help="track players in the shot windows of a probe (TASK 026)"
    )
    track_parser.add_argument(
        "--probe", type=Path, required=True, help="player_probe.json (TASK 024)"
    )
    track_parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/game.mp4"),
        help="source video (default: data/raw/game.mp4)",
    )
    track_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/player_tracking.yaml"),
        help="tracking configuration (default: configs/player_tracking.yaml)",
    )
    track_parser.add_argument(
        "--no-video", action="store_true", help="skip the overlay video"
    )
    track_parser.add_argument(
        "--crop-labels",
        type=Path,
        help="reviewed team_crop_labels.json to check tracks against (TASK 025)",
    )
    track_parser.add_argument(
        "--whole-video",
        action="store_true",
        help="track every frame of a probe run with all_frames as one window "
        "(TASK 027)",
    )
    track_parser.add_argument(
        "--out", type=Path, required=True, help="new output directory"
    )
    track_parser.set_defaults(handler=_players_track_command)
    numbers_parser = players_commands.add_parser(
        "sample-number-crops",
        help="sample jersey-number crops from a probe for labelling (TASK 028)",
    )
    numbers_parser.add_argument(
        "--probe", type=Path, required=True, help="player_probe.json (TASK 024)"
    )
    numbers_parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/game.mp4"),
        help="source video (default: data/raw/game.mp4)",
    )
    numbers_parser.add_argument(
        "--labels",
        type=Path,
        default=Path("data/annotations/number_crop_labels.json"),
        help="new labels file; crops go to a directory named after it",
    )
    numbers_parser.add_argument("--count", type=int, default=200)
    numbers_parser.add_argument("--min-confidence", type=float, default=0.3)
    numbers_parser.set_defaults(handler=_players_sample_number_crops_command)
    read_parser = players_commands.add_parser(
        "read-numbers",
        help="measure jersey-number reading on reviewed number crops (TASK 028)",
    )
    read_parser.add_argument(
        "--probe", type=Path, required=True, help="player_probe.json (TASK 024)"
    )
    read_parser.add_argument(
        "--labels",
        type=Path,
        default=Path("data/annotations/number_crop_labels.json"),
        help="reviewed number crop labels",
    )
    read_parser.add_argument(
        "--tracks",
        type=Path,
        help="player_tracks.json (TASK 026) for the temporal vote",
    )
    read_parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/game.mp4"),
        help="source video (default: data/raw/game.mp4)",
    )
    read_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/number_reading.yaml"),
        help="reading configuration (default: configs/number_reading.yaml)",
    )
    read_parser.add_argument(
        "--out", type=Path, required=True, help="new output directory"
    )
    read_parser.set_defaults(handler=_players_read_numbers_command)
    enrol_parser = players_commands.add_parser(
        "enrol",
        help="fragment features, team clusters and the player-list proposal (TASK 027)",
    )
    enrol_parser.add_argument(
        "--probe", type=Path, required=True, help="player_probe.json (all_frames)"
    )
    enrol_parser.add_argument(
        "--tracks",
        type=Path,
        required=True,
        help="player_tracks.json of `players track --whole-video`",
    )
    enrol_parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/game.mp4"),
        help="source video (default: data/raw/game.mp4)",
    )
    enrol_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/player_identity.yaml"),
        help="identity configuration (default: configs/player_identity.yaml)",
    )
    enrol_parser.add_argument(
        "--out", type=Path, required=True, help="new output directory"
    )
    enrol_parser.set_defaults(handler=_players_enrol_command)
    identity_crops_parser = players_commands.add_parser(
        "sample-identity-crops",
        help="sample player crops of the test span for identity labels (TASK 027)",
    )
    identity_crops_parser.add_argument(
        "--probe", type=Path, required=True, help="player_probe.json (all_frames)"
    )
    identity_crops_parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/game.mp4"),
        help="source video (default: data/raw/game.mp4)",
    )
    identity_crops_parser.add_argument(
        "--labels",
        type=Path,
        default=Path("data/annotations/identity_crop_labels.json"),
        help="new labels file; crops go to a directory named after it",
    )
    identity_crops_parser.add_argument("--start", type=float, default=30.0)
    identity_crops_parser.add_argument("--end", type=float, default=175.2)
    identity_crops_parser.add_argument("--count", type=int, default=300)
    identity_crops_parser.add_argument("--min-confidence", type=float, default=0.5)
    identity_crops_parser.set_defaults(handler=_players_sample_identity_crops_command)
    identify_parser = players_commands.add_parser(
        "identify",
        help="team + number identities of the whole-video fragments (TASK 027)",
    )
    identify_parser.add_argument(
        "--enrolment", type=Path, required=True, help="output of `players enrol`"
    )
    identify_parser.add_argument(
        "--tracks",
        type=Path,
        required=True,
        help="player_tracks.json of `players track --whole-video`",
    )
    identify_parser.add_argument(
        "--player-list",
        type=Path,
        default=Path("data/annotations/player_list.json"),
        help="the user-confirmed player list",
    )
    identify_parser.add_argument(
        "--crop-labels",
        type=Path,
        help="reviewed identity_crop_labels.json to measure against",
    )
    identify_parser.add_argument(
        "--ground-truth",
        type=Path,
        help="ground_truth.json 1.1: look up the annotated shooters",
    )
    identify_parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/game.mp4"),
        help="source video (default: data/raw/game.mp4)",
    )
    identify_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/player_identity.yaml"),
        help="identity configuration (default: configs/player_identity.yaml)",
    )
    identify_parser.add_argument(
        "--no-video", action="store_true", help="skip the overlay video"
    )
    identify_parser.add_argument(
        "--out", type=Path, required=True, help="new output directory"
    )
    identify_parser.set_defaults(handler=_players_identify_command)
    features_parser = players_commands.add_parser(
        "identity-features",
        help="colour and number readings of every detection of the video (D040)",
    )
    features_parser.add_argument(
        "--probe", type=Path, required=True, help="whole-video player_probe.json"
    )
    track_ids_parser = players_commands.add_parser(
        "track-identities",
        help="tracking with the number in the loop, measured (TASK 027, D040)",
    )
    track_ids_parser.add_argument(
        "--features", type=Path, required=True, help="output of identity-features"
    )
    track_ids_parser.add_argument(
        "--enrolment", type=Path, required=True, help="output of `players enrol`"
    )
    track_ids_parser.add_argument(
        "--player-list",
        type=Path,
        default=Path("data/annotations/player_list.json"),
        help="the user-confirmed player list",
    )
    track_ids_parser.add_argument(
        "--crop-labels",
        type=Path,
        help="reviewed identity_crop_labels.json to measure against",
    )
    track_ids_parser.add_argument(
        "--ground-truth",
        type=Path,
        help="ground_truth.json 1.1: look up the annotated shooters",
    )
    track_ids_parser.add_argument(
        "--no-video", action="store_true", help="skip the overlay video"
    )
    for sub in (features_parser, track_ids_parser):
        sub.add_argument(
            "--input",
            type=Path,
            default=Path("data/raw/game.mp4"),
            help="source video (default: data/raw/game.mp4)",
        )
        sub.add_argument(
            "--config",
            type=Path,
            default=Path("configs/identity_tracking.yaml"),
            help="configuration (default: configs/identity_tracking.yaml)",
        )
        sub.add_argument("--out", type=Path, required=True, help="new output directory")
    features_parser.set_defaults(handler=_players_identity_features_command)
    track_ids_parser.set_defaults(handler=_players_track_identities_command)
    shooters_parser = players_commands.add_parser(
        "attribute-shooters",
        help="who released each classified shot (TASK 029)",
    )
    shooters_parser.add_argument(
        "--shots", type=Path, required=True, help="shots.json of `shots classify`"
    )
    shooters_parser.add_argument(
        "--ball-tracks", type=Path, required=True, help="ball_tracks.json"
    )
    shooters_parser.add_argument(
        "--identities",
        type=Path,
        required=True,
        help="output of `players track-identities` (tracked_points.json)",
    )
    shooters_parser.add_argument(
        "--ground-truth", type=Path, help="ground_truth.json 1.1 with shooters"
    )
    shooters_parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/game.mp4"),
        help="source video (default: data/raw/game.mp4)",
    )
    shooters_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/shooter_attribution.yaml"),
        help="configuration (default: configs/shooter_attribution.yaml)",
    )
    shooters_parser.add_argument(
        "--out", type=Path, required=True, help="new output directory"
    )
    shooters_parser.set_defaults(handler=_players_attribute_shooters_command)


def _add_ball_commands(commands: argparse._SubParsersAction) -> None:
    ball_parser = commands.add_parser("ball", help="ball detection and tracking")
    ball_commands = ball_parser.add_subparsers(dest="ball_command", required=True)
    detect_parser = ball_commands.add_parser(
        "detect",
        help="detector + camera motion on every frame of a segment (TASK 012)",
    )
    detect_parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/game.mp4"),
        help="source video (default: data/raw/game.mp4)",
    )
    detect_parser.add_argument(
        "--segments",
        type=Path,
        default=Path("data/annotations/segments.json"),
        help="segment selection (default: data/annotations/segments.json)",
    )
    detect_parser.add_argument("--segment", required=True, help="segment ID")
    detect_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/ball_tracking.yaml"),
        help="ball tracking configuration (default: configs/ball_tracking.yaml)",
    )
    detect_parser.add_argument(
        "--device", choices=[d.value for d in Device], help="override the device"
    )
    detect_parser.add_argument(
        "--out", type=Path, required=True, help="new output directory"
    )
    detect_parser.set_defaults(handler=_ball_detect_command)
    track_parser = ball_commands.add_parser(
        "track", help="link segment ball detections into tracks (TASK 012)"
    )
    track_parser.add_argument(
        "--detections",
        type=Path,
        required=True,
        help="segment_detections.json written by 'ball detect'",
    )
    track_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/ball_tracking.yaml"),
        help="ball tracking configuration (default: configs/ball_tracking.yaml)",
    )
    track_parser.add_argument(
        "--ground-truth",
        type=Path,
        default=Path("data/annotations/ground_truth.json"),
        help="shot windows for the report (default: "
        "data/annotations/ground_truth.json; skipped if absent)",
    )
    track_parser.add_argument(
        "--out", type=Path, required=True, help="new output directory"
    )
    track_parser.add_argument(
        "--no-video", action="store_true", help="skip the overlay video"
    )
    track_parser.set_defaults(handler=_ball_track_command)


def _add_hoop_input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--rois",
        type=Path,
        default=Path("data/annotations/hoop_rois.json"),
        help="hoop ROI manifest (default: data/annotations/hoop_rois.json)",
    )
    parser.add_argument(
        "--segments",
        type=Path,
        default=Path("data/annotations/segments.json"),
        help="segment selection (default: data/annotations/segments.json)",
    )
    parser.add_argument("--segment", required=True, help="segment ID")


def _add_hoop_commands(commands: argparse._SubParsersAction) -> None:
    hoop_parser = commands.add_parser("hoop", help="manual hoop ROI operations")
    hoop_commands = hoop_parser.add_subparsers(dest="hoop_command", required=True)
    render_parser = hoop_commands.add_parser(
        "render", help="overlay video of hoop ROIs over one segment"
    )
    _add_hoop_input_arguments(render_parser)
    render_parser.add_argument(
        "--out", type=Path, required=True, help="new MP4 output path"
    )
    render_parser.add_argument(
        "--width", type=int, default=1280, help="output width in pixels"
    )
    render_parser.set_defaults(handler=_hoop_render_command)
    track_parser = hoop_commands.add_parser(
        "track", help="propagate hoop keyframes over one segment (TASK 011)"
    )
    _add_hoop_input_arguments(track_parser)
    track_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/hoop_tracking.yaml"),
        help="tracking configuration (default: configs/hoop_tracking.yaml)",
    )
    track_parser.add_argument(
        "--out", type=Path, required=True, help="new output directory"
    )
    track_parser.add_argument(
        "--no-video", action="store_true", help="skip the overlay video"
    )
    track_parser.set_defaults(handler=_hoop_track_command)


def _parse_roi(value: str):
    from basketvision.models.base import Roi

    try:
        x1, y1, x2, y2 = (int(part) for part in value.split(","))
        return Roi(x1=x1, y1=y1, x2=x2, y2=y2)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected X1,Y1,X2,Y2 integers with a positive area, got '{value}'"
        ) from exc


def _add_models_commands(commands: argparse._SubParsersAction) -> None:
    models_parser = commands.add_parser("models", help="detector registry operations")
    models_commands = models_parser.add_subparsers(dest="models_command", required=True)

    def add_config(parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--config",
            type=Path,
            default=DEFAULT_MODELS_CONFIG,
            help=f"models YAML (default: {DEFAULT_MODELS_CONFIG})",
        )

    list_parser = models_commands.add_parser(
        "list", help="list configured detectors, approval and cache status"
    )
    add_config(list_parser)
    list_parser.set_defaults(handler=_models_list_command)

    fetch_parser = models_commands.add_parser(
        "fetch", help="download approved weights over HTTPS and verify checksums"
    )
    fetch_parser.add_argument(
        "model", nargs="?", help="model key (default: active_detector)"
    )
    add_config(fetch_parser)
    fetch_parser.add_argument(
        "--accept-license",
        action="store_true",
        help="confirm the recorded weights license before downloading",
    )
    fetch_parser.set_defaults(handler=_models_fetch_command)

    predict_parser = models_commands.add_parser(
        "predict", help="run a detector on frames from `video frames`"
    )
    predict_parser.add_argument(
        "--frames-manifest",
        type=Path,
        required=True,
        help="frames_manifest.json written by `basketvision video frames`",
    )
    predict_parser.add_argument(
        "--out", type=Path, required=True, help="new output directory"
    )
    predict_parser.add_argument("--model", help="model key (default: active_detector)")
    predict_parser.add_argument(
        "--device",
        choices=[device.value for device in Device],
        help="force a device instead of the configured priority",
    )
    predict_parser.add_argument(
        "--no-overlays", action="store_true", help="skip overlay JPEGs"
    )
    predict_parser.add_argument(
        "--roi",
        type=_parse_roi,
        help="crop X1,Y1,X2,Y2 in source pixels before inference "
        "(boxes stay in full-frame coordinates)",
    )
    add_config(predict_parser)
    predict_parser.set_defaults(handler=_models_predict_command)

    benchmark_parser = models_commands.add_parser(
        "benchmark",
        help="label-free ball benchmark of detector variants (TASK 009)",
    )
    benchmark_parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/benchmark.yaml"),
        help="benchmark YAML (default: configs/benchmark.yaml)",
    )
    benchmark_parser.add_argument(
        "--out", type=Path, required=True, help="new output directory"
    )
    benchmark_parser.set_defaults(handler=_models_benchmark_command)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level command-line parser."""
    parser = argparse.ArgumentParser(
        prog="basketvision",
        description="Auditable local pipeline for basketball event detection.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="increase logging verbosity (repeat for debug output)",
    )
    commands = parser.add_subparsers(dest="command")
    video_parser = commands.add_parser("video", help="video metadata operations")
    video_commands = video_parser.add_subparsers(dest="video_command", required=True)
    inspect_parser = video_commands.add_parser(
        "inspect",
        help="validate an MP4 and write ffprobe metadata",
    )
    inspect_parser.add_argument("input", type=Path, help="path to the source MP4")
    inspect_parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="output directory for video_report.json",
    )
    inspect_parser.set_defaults(handler=_inspect_command)
    frames_parser = video_commands.add_parser(
        "frames",
        help="sample PTS-mapped JPEG frames and build a contact sheet",
    )
    frames_parser.add_argument("input", type=Path, help="path to the source MP4")
    frames_parser.add_argument(
        "--every-sec",
        type=float,
        required=True,
        help="source-time interval between sampling targets",
    )
    frames_parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="new output directory for frames and manifest",
    )
    frames_parser.set_defaults(handler=_frames_command)
    extract_parser = video_commands.add_parser(
        "extract",
        help="extract approved segments with explicit timestamp semantics",
    )
    extract_parser.add_argument("input", type=Path, help="path to the source MP4")
    extract_parser.add_argument(
        "--segments",
        type=Path,
        required=True,
        help="validated TASK 004 segments.json manifest",
    )
    extract_parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="new output directory for MP4 segments and extraction manifest",
    )
    extract_parser.add_argument(
        "--mode",
        choices=[mode.value for mode in ExtractionMode],
        default=ExtractionMode.PRECISE.value,
        help=(
            "precise re-encodes for frame-accurate bounds (default); "
            "stream-copy avoids re-encoding but is keyframe-limited"
        ),
    )
    extract_parser.set_defaults(handler=_extract_command)
    _add_models_commands(commands)
    _add_hoop_commands(commands)
    _add_ball_commands(commands)
    _add_players_commands(commands)
    _add_shots_commands(commands)
    _add_events_commands(commands)
    _add_evaluate_command(commands)
    _add_export_commands(commands)
    _add_run_command(commands)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the BasketVision command-line interface."""
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.verbose)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 0
    try:
        return int(handler(args))
    except BasketVisionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
