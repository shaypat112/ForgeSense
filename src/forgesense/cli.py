"""Command-line entry point for local dataset checks and evaluation."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from forgesense.manifest import read_manifest, validate_splits


def main() -> int:
    parser = argparse.ArgumentParser(prog="forgesense")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate", help="check a dataset manifest")
    validate.add_argument("--manifest", type=Path, required=True)
    evaluate = commands.add_parser("evaluate", help="score a frozen evaluation split")
    for argument in ("config", "manifest", "profile", "root", "out"):
        evaluate.add_argument(f"--{argument}", type=Path, required=True)
    inspect = commands.add_parser("inspect", help="score one local WAV")
    inspect.add_argument("--profile", type=Path, required=True)
    inspect.add_argument("--wav", type=Path, required=True)
    serve = commands.add_parser("serve", help="run the inspection API on loopback")
    serve.add_argument("--profile", type=Path, action="append", default=[])
    serve.add_argument("--run-summary", action="append", default=[], metavar="RUN_ID=PATH")
    serve.add_argument("--port", type=int, default=8000, choices=range(1, 65536), metavar="PORT")
    args = parser.parse_args()

    try:
        if args.command == "serve":
            import uvicorn

            from forgesense.api import create_app

            uvicorn.run(
                create_app(args.profile, args.run_summary),
                host="127.0.0.1",
                port=args.port,
                proxy_headers=False,
            )
            return 0
        if args.command == "inspect":
            from forgesense.artifacts import load_profile
            from forgesense.inspection import inspect_wav

            print(json.dumps(asdict(inspect_wav(args.wav, load_profile(args.profile)))))
            return 0
        if args.command == "evaluate":
            from forgesense.evaluate import evaluate_run

            metrics = evaluate_run(args.config, args.manifest, args.profile, args.root, args.out)
            print(json.dumps(metrics))
            return 0
        clips = read_manifest(args.manifest)
        counts = validate_splits(clips)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(json.dumps({
        "split_counts": counts,
        "missing_recording_groups": sum(not clip.recording_group for clip in clips),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
