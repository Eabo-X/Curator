# SPDX-License-Identifier: Apache-2.0
"""Project entry points keep pending evaluation work distinguishable from success."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .artifacts import ArtifactStore
from .config import load_config
from .pipeline import MainPipeline
from .queries import compare_artifacts, trace_record
from .validation import CHECKS, main_pipeline_plan, validation_plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="curator-pretrain")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Describe implementation and evaluation gates without running models")
    plan.add_argument("--config", type=Path, required=True)
    run = commands.add_parser("run", help="Execute the NeMo-native ingest/clean composition on Linux")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--until", choices=["normalize", "clean"], default="clean")
    run.add_argument("--resume-run-id")
    reference = commands.add_parser(
        "run-reference", help="Run the bounded CPU golden reference, not the main pipeline"
    )
    reference.add_argument("--config", type=Path, required=True)
    reference.add_argument("--until", choices=["normalize", "exact", "verify"], default="exact")
    reference.add_argument("--resume-run-id")
    inspect = commands.add_parser("inspect", help="Verify a committed artifact and show its manifest")
    inspect.add_argument("--root", type=Path, required=True)
    inspect.add_argument("--artifact-id", required=True)
    trace = commands.add_parser("trace", help="Trace a kept, rejected or malformed record back to its raw input")
    trace.add_argument("--root", type=Path, required=True)
    trace.add_argument("--artifact-id", required=True)
    trace.add_argument("--record-id", required=True)
    compare = commands.add_parser("compare", help="Compare saved record versions without running model evaluation")
    compare.add_argument("--root", type=Path, required=True)
    compare.add_argument("--left", required=True)
    compare.add_argument("--right", required=True)
    validation = commands.add_parser("validation-plan", help="Print the required checks; never marks them passed")
    validation.add_argument("--kind", choices=sorted(CHECKS), required=True)
    validation.add_argument("--eval-manifest")
    args = parser.parse_args(argv)
    try:
        if args.command == "trace":
            result = trace_record(ArtifactStore(args.root), args.artifact_id, args.record_id)
        elif args.command == "compare":
            result = compare_artifacts(ArtifactStore(args.root), args.left, args.right)
        elif args.command == "inspect":
            store = ArtifactStore(args.root)
            result = store.verify(store.resolve(args.artifact_id))
        elif args.command == "validation-plan":
            result = validation_plan(args.kind, args.eval_manifest)
        else:
            config = load_config(args.config, check_files=args.command != "plan")
            if args.command == "plan":
                result = main_pipeline_plan(config)
            elif args.command == "run-reference":
                from .reference_pipeline import ReferencePipeline

                result = ReferencePipeline(config, resume_run_id=args.resume_run_id).run(args.until)
            else:
                result = MainPipeline(config, resume_run_id=args.resume_run_id).run(args.until)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0
