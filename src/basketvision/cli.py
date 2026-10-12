"""Command-line entry point for BasketVision."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from basketvision import __version__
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
