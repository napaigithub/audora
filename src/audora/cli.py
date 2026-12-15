"""Command line: `audora master FILE... [--style S] [--target T] [--out DIR] [--format wav|mp3]`."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from audora.audio import load_audio
from audora.batch import process_batch
from audora.chain import MasterSettings
from audora.styles import STYLES, TARGETS


def _target(text: str) -> float:
    if text in TARGETS:
        return TARGETS[text]
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a number of LUFS or one of {', '.join(TARGETS)}") from None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="audora", description="AUDORA - master Suno tracks locally")
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("master", help="master one or more audio files")
    m.add_argument("files", nargs="+", type=Path)
    m.add_argument("--style", choices=sorted(STYLES), default="balanced")
    m.add_argument("--target", type=_target, default=TARGETS["streaming"],
                   help="LUFS number or one of: " + ", ".join(TARGETS) + " (default streaming = -14)")
    m.add_argument("--ceiling", type=float, default=-1.0, help="true-peak ceiling in dBTP (default -1)")
    m.add_argument("--out", type=Path, help="output folder (default: next to the first input)")
    m.add_argument("--format", choices=["wav", "mp3"], default="wav")
    m.add_argument("--reference", type=Path, help="match tone and loudness to this track")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = MasterSettings(style=args.style, target_lufs=args.target, ceiling_dbtp=args.ceiling)
    out_dir = args.out or args.files[0].parent
    reference = None
    if args.reference is not None:
        try:
            reference = load_audio(args.reference)
        except ValueError as exc:
            print(f"FAILED reference: {exc}")
            return 1

    def progress(done: int, total: int) -> None:
        print(f"[{done}/{total}]", flush=True)

    failures = 0
    for item in process_batch(args.files, out_dir, settings, args.format, reference, progress):
        if item.error:
            failures += 1
            print(f"FAILED {item.source.name}: {item.error}")
            continue
        after = item.result.after
        print(f"OK     {item.source.name} -> {item.output}  "
              f"({after.loudness_lufs:.1f} LUFS, {after.true_peak_dbtp:.1f} dBTP)")
        for warning in item.result.warnings:
            print(f"       warning: {warning}")
    return 1 if failures else 0
