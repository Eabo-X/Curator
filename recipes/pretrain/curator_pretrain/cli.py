# SPDX-License-Identifier: Apache-2.0
"""Project entry points keep pending evaluation work distinguishable from success."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .artifacts import ArtifactStore
from .config import RECIPE_DIR, load_config
from .extensions import component_catalog
from .incremental import build_update_plan
from .pipeline import MainPipeline
from .queries import compare_artifacts, trace_record
from .validation import CHECKS, main_pipeline_plan, validation_plan


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="curator-pretrain")
    commands = parser.add_subparsers(dest="command", required=True)
    pool_import = commands.add_parser(
        "import-pool", help="Seal existing external curation, CPT reports and approval evidence"
    )
    pool_import.add_argument("--root", type=Path, required=True)
    pool_import.add_argument("--manifest", type=Path, required=True)
    pool_import.add_argument("--resume-run-id")
    plan = commands.add_parser("plan", help="Describe implementation and evaluation gates without running models")
    plan.add_argument("--config", type=Path, required=True)
    plan.add_argument(
        "--from-l1",
        action="append",
        default=[],
        help="Plan from a sealed normalized L1 artifact ID; repeat for multiple inputs",
    )
    update = commands.add_parser(
        "plan-update", help="Compare source files with a previous plan; do not execute or reuse stage outputs"
    )
    update.add_argument("--config", type=Path, required=True)
    update.add_argument("--previous-plan", type=Path, help="JSON output saved from an earlier plan-update")
    run = commands.add_parser("run", help="Execute the NeMo-native ingest/clean composition on Linux")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--until", choices=["normalize", "clean"], default="clean")
    run.add_argument("--resume-run-id")
    run.add_argument(
        "--from-l1", action="append", default=[], help="Start cleaning from a sealed normalized L1 artifact ID"
    )
    reference = commands.add_parser(
        "run-reference", help="Run the bounded CPU golden reference, not the main pipeline"
    )
    reference.add_argument("--config", type=Path, required=True)
    reference.add_argument("--until", choices=["normalize", "exact", "verify"], default="exact")
    reference.add_argument("--resume-run-id")
    components = commands.add_parser(
        "components", help="Inspect registered contributor interfaces and effective parameters"
    )
    components.add_argument("--config", type=Path, required=True)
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
    return parser


def main(argv: list[str] | None = None) -> int:  # noqa: C901
    args = _parser().parse_args(argv)
    try:
        if args.command == "import-pool":
            from .pool_import import import_pool

            result = import_pool(args.root, args.manifest, args.resume_run_id)
        elif args.command == "trace":
            result = trace_record(ArtifactStore(args.root), args.artifact_id, args.record_id)
        elif args.command == "compare":
            result = compare_artifacts(ArtifactStore(args.root), args.left, args.right)
        elif args.command == "inspect":
            store = ArtifactStore(args.root)
            result = store.verify(store.resolve(args.artifact_id))
        elif args.command == "validation-plan":
            result = validation_plan(args.kind, args.eval_manifest)
        elif args.command == "components":
            result = component_catalog(load_config(args.config, check_files=False, require_sources=False), RECIPE_DIR)
        elif args.command == "plan-update":
            previous = json.loads(args.previous_plan.read_text(encoding="utf-8")) if args.previous_plan else None
            result = build_update_plan(load_config(args.config, require_sources=False), previous)
        else:
            fixed_l1 = args.from_l1 if args.command in {"plan", "run"} else []
            config = load_config(
                args.config, check_files=args.command != "plan" and not fixed_l1, require_sources=not fixed_l1
            )
            if args.command == "plan":
                result = main_pipeline_plan(config, input_artifacts=fixed_l1)
            elif args.command == "run-reference":
                from .reference_pipeline import ReferencePipeline

                result = ReferencePipeline(config, resume_run_id=args.resume_run_id).run(args.until)
            else:
                result = MainPipeline(config, resume_run_id=args.resume_run_id, input_artifacts=fixed_l1).run(
                    args.until
                )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0
