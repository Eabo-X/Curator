# SPDX-License-Identifier: Apache-2.0
"""Main workflow: compose NeMo stages; the CPU reference is a separate entry point."""

from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .artifacts import ArtifactStore
from .config import RECIPE_DIR, REPOSITORY, validate_main_sources
from .contracts import ArtifactRef, ContractError, digest
from .extensions import ACTIVE_SLOTS, resolve_extensions
from .fragments import FragmentContext, adopt_fragments
from .inputs import resolve_l1_inputs
from .source_adapter import cleaned_level, nonempty_text, source_inventory
from .tracking import TrackedRun

if TYPE_CHECKING:
    from nemo_curator.backends.base import BaseExecutor
    from nemo_curator.stages.base import ProcessingStage
    from nemo_curator.tasks import FileGroupTask

    from .artifacts import Snapshot
    from .curator_stages import TrackedParquetShardWriter


class MainPipeline(TrackedRun):
    def __init__(
        self,
        config: dict[str, Any],
        *,
        resume_run_id: str | None = None,
        input_artifacts: list[str] | None = None,
    ):
        if not input_artifacts:
            validate_main_sources(config)
        if sys.platform != "linux":
            msg = (
                "The main pipeline requires the Linux NeMo environment. CPU comparisons use run-reference explicitly."
            )
            raise ContractError(msg)
        try:
            import nemo_curator

            from . import curator_stages  # noqa: F401
        except ImportError as exc:
            msg = "Install this fork of NeMo Curator and its text dependencies in the existing Linux environment first"
            raise ContractError(msg) from exc
        if Path(nemo_curator.__file__).resolve().parent != REPOSITORY / "nemo_curator":
            msg = "NeMo Curator and this editable recipe must use the same fork checkout"
            raise ContractError(msg)
        self.backend = config.get("execution", {}).get("backend", "xenna")
        if Path(config["tracking_root"]).resolve().is_relative_to(REPOSITORY):
            msg = "Contributor outputs must stay outside the source repository"
            raise ContractError(msg)
        self.components = resolve_extensions(config, RECIPE_DIR)
        self.l1_refs = (
            resolve_l1_inputs(
                ArtifactStore(config["tracking_root"]),
                input_artifacts,
                maximum_records=config.get("limits", {}).get("max_records", 5000),
                maximum_input_bytes=config.get("limits", {}).get("max_input_bytes", 67_108_864),
            )
            if input_artifacts
            else ()
        )
        context = {
            "input_artifacts": [ref.to_dict() for ref in self.l1_refs],
            "components": {
                slot: [binding.describe() for binding in self.components[slot]] for slot in sorted(self.components)
            },
        }
        super().__init__(
            config, execution_mode=f"nemo_{self.backend}", resume_run_id=resume_run_id, execution_context=context
        )

    def run(self, until: str = "clean") -> dict[str, Any]:
        return super().run(until)

    def _executor(self) -> BaseExecutor:
        settings = deepcopy(self.config.get("execution", {}).get("executor_config", {}))
        if self.backend == "xenna":
            from nemo_curator.backends.xenna import XennaExecutor

            return XennaExecutor(config=settings)
        from nemo_curator.backends.ray_data import RayDataExecutor

        return RayDataExecutor(config=settings)

    @staticmethod
    def _tasks(paths: list[str], parent_artifacts: dict[str, str]) -> list[FileGroupTask]:
        from nemo_curator.stages.file_partitioning import FilePartitioningStage
        from nemo_curator.tasks import EmptyTask

        tasks = FilePartitioningStage(file_paths=paths, files_per_partition=1).process(EmptyTask())
        found = {str(Path(task.data[0]).resolve()) for task in tasks if len(task.data) == 1}
        if found != {str(Path(path).resolve()) for path in paths} or len(tasks) != len(paths):
            msg = "Native file planning must cover each sealed input exactly once"
            raise ContractError(msg)
        for task in tasks:
            name = str(Path(task.data[0]).resolve())
            task._metadata = {
                **task._metadata,
                "project_partition_id": digest({"file": name, "input_artifact_id": parent_artifacts[name]}),
                "project_input_artifact_id": parent_artifacts[name],
            }
        return tasks

    def _artifact_tasks(self, refs: tuple[ArtifactRef, ...]) -> list[FileGroupTask]:
        files = {}
        for ref in refs:
            self.store.verify(ref)
            files.update(
                {
                    str(path.resolve()): ref.artifact_id
                    for path in sorted((self.store.root / ref.relative_path / "data").glob("*.parquet"))
                }
            )
        return self._tasks(list(files), files)

    @staticmethod
    def _writer(snapshot: Snapshot, input_id: str = "", channel: str = "data") -> TrackedParquetShardWriter:
        from .curator_stages import TrackedParquetShardWriter

        return TrackedParquetShardWriter(
            attempt_root=str(snapshot.work.parent),
            application_id=snapshot.application.application_id,
            attempt_id=snapshot.attempt_id,
            input_artifact_id=input_id,
            channel=channel,
        )

    @staticmethod
    def _context(snapshot: Snapshot, parent_id: str, channel: str = "data") -> FragmentContext:
        return FragmentContext(
            snapshot.work.parent, snapshot.application.application_id, snapshot.attempt_id, parent_id, channel
        )

    def _run_tasks(
        self,
        snapshot: Snapshot,
        tasks: list[FileGroupTask],
        stages: list[ProcessingStage],
        *,
        channel: str = "data",
        source_normalization: bool = False,
    ) -> list[FileGroupTask]:
        from nemo_curator.pipeline import Pipeline
        from nemo_curator.tasks import FileGroupTask

        plan = {task._metadata["project_partition_id"] for task in tasks}
        result = Pipeline(name=snapshot.application.operation + ":" + channel, stages=stages).run(
            executor=self._executor(),
            initial_tasks=tasks,
        )
        outputs = list(result or [])
        if len(outputs) != len(tasks) or any(not isinstance(task, FileGroupTask) for task in outputs):
            msg = "NeMo did not return every planned partition; failed or incomplete tasks cannot be published"
            raise ContractError(msg)
        receipts = [Path(task._metadata["project_fragment_receipt"]) for task in outputs]
        adopt_fragments(snapshot, receipts, plan, channel, source_normalization=source_normalization)
        return outputs

    def _normalize(self, source: dict[str, Any], raw: ArtifactRef) -> ArtifactRef:
        from .curator_stages import SourceNormalizationReader

        provenance = self.store.verify(raw)["metadata"]
        root = self.store.root / raw.relative_path
        files = {
            str((root / "raw" / f"{item['file_order']:06d}-{item['name']}").resolve()): raw.artifact_id
            for item in provenance["files"]
        }

        def apply(snapshot: Snapshot) -> dict[str, Any]:
            tasks = self._tasks(list(files), files)
            outputs = self._run_tasks(
                snapshot,
                tasks,
                [
                    SourceNormalizationReader(
                        source=source,
                        provenance=provenance,
                        raw_root=str(root),
                        context=self._context(snapshot, raw.artifact_id),
                        maximum_records=self.max_records,
                    ),
                    self._writer(snapshot, raw.artifact_id),
                ],
                source_normalization=True,
            )
            plan = {task._metadata["project_partition_id"] for task in tasks}
            for channel in ("errors", "decisions"):
                receipts = [Path(task._metadata[f"project_{channel}_receipt"]) for task in outputs]
                adopt_fragments(snapshot, receipts, plan, channel, source_normalization=True)
            total = snapshot.counts["data"] + snapshot.counts["errors"]
            if total > self.max_records:
                msg = "Source exceeds the current coordinator record bound; distributed tracking joins are pending"
                raise ContractError(msg)
            return {
                "level": "L1",
                "normalization_status": "completed",
                "source_id": source["source_id"],
                "input_records": total,
                "error_records": snapshot.counts["errors"],
                "eligible_for_training": False,
            }

        parameters = {
            key: source.get(key) for key in ("source_id", "text_field", "id_field", "language", "data_types")
        }
        return self._execute("nemo_normalize:" + source["source_id"], parameters, (raw,), apply)

    def _map(
        self, name: str, parent: ArtifactRef, stages: list[ProcessingStage], parameters: dict[str, Any]
    ) -> ArtifactRef:
        from nemo_curator.stages.text.io.reader.parquet import ParquetReaderStage

        def apply(snapshot: Snapshot) -> dict[str, Any]:
            self._run_tasks(
                snapshot,
                self._artifact_tasks((parent,)),
                [
                    ParquetReaderStage(allow_empty=True),
                    *stages,
                    self._writer(snapshot, parent.artifact_id),
                ],
            )
            if snapshot.counts["data"] != self.store.verify(parent)["counts"]["data"]:
                msg = "Map extensions must retain every record ID; use explicit rejection or split/merge contracts"
                raise ContractError(msg)
            return {
                "level": "L1",
                "normalization_status": "completed",
                "eligible_for_training": False,
                "decontamination_status": "eval_pending",
            }

        return self._execute(name, parameters, (parent,), apply)

    def _clean(self, source: dict[str, Any], parent: ArtifactRef) -> ArtifactRef:
        from nemo_curator.stages.text.filters.score_filter import Filter, Score
        from nemo_curator.stages.text.io.reader.parquet import ParquetReaderStage
        from nemo_curator.stages.text.modifiers.modifier import Modify

        from .curator_stages import KEEP_FIELD, CleaningDecisionTap
        from .dedup import content_id

        cleaner = self.components["cleaner"][0]
        namespace = f"{source['source_id']}:{parent.artifact_id}"
        changed = self._map(
            "nemo_clean_transform:" + namespace,
            parent,
            [
                *cleaner.build(),
                Score(score_fn=content_id, score_field="trace_content_hash"),
                Modify(modifier_fn=cleaned_level, input_fields="level"),
            ],
            {"component": cleaner.describe()},
        )
        for index, component in enumerate(self.components["after_clean"]):
            changed = self._map(
                f"nemo_after_clean:{namespace}:{index}:{component.spec.name}@{component.spec.version}",
                changed,
                [
                    *component.build(),
                    Score(score_fn=content_id, score_field="trace_content_hash"),
                    Modify(modifier_fn=cleaned_level, input_fields="level"),
                ],
                {"component": component.describe()},
            )
        marked = self._map(
            "nemo_clean_mark:" + namespace,
            changed,
            [
                Modify(modifier_fn=nonempty_text, input_fields="text", output_fields=KEEP_FIELD),
            ],
            {"rule": "nonempty_text"},
        )

        def apply(snapshot: Snapshot) -> dict[str, Any]:
            tasks = self._artifact_tasks((marked,))
            for channel in ("data", "rejected"):
                stages = [ParquetReaderStage(allow_empty=True)]
                if channel == "data":
                    stages.append(
                        CleaningDecisionTap(context=self._context(snapshot, marked.artifact_id, "decisions"))
                    )
                stages.extend(
                    [
                        Filter(filter_fn=bool, filter_field=KEEP_FIELD, invert=channel == "rejected"),
                        self._writer(snapshot, marked.artifact_id, channel),
                    ]
                )
                outputs = self._run_tasks(snapshot, tasks, stages, channel=channel)
                if channel == "data":
                    receipts = [Path(task._metadata["project_decisions_receipt"]) for task in outputs]
                    plan = {task._metadata["project_partition_id"] for task in tasks}
                    adopt_fragments(snapshot, receipts, plan, "decisions")
            expected = self.store.verify(marked)["counts"]["data"]
            if (
                snapshot.counts["data"] + snapshot.counts["rejected"] != expected
                or snapshot.counts["decisions"] != expected
            ):
                msg = "Cleaning must account for every input record in retained, rejected and decision channels"
                raise ContractError(msg)
            return {
                "level": "L1",
                "normalization_status": "completed",
                "source_id": source["source_id"],
                "eligible_for_training": False,
                "deduplication_status": "integration_pending",
                "decontamination_status": "eval_pending",
            }

        return self._execute("nemo_clean_select:" + namespace, {"rule": "nonempty_text"}, (marked,), apply)

    def _merge(self, refs: tuple[ArtifactRef, ...]) -> ArtifactRef:
        from nemo_curator.stages.text.io.reader.parquet import ParquetReaderStage

        def apply(snapshot: Snapshot) -> dict[str, Any]:
            if sum(self.store.verify(ref)["counts"]["data"] for ref in refs) > self.max_records:
                msg = "Combined corpus exceeds the current tracking coordinator bound"
                raise ContractError(msg)
            self._run_tasks(
                snapshot,
                self._artifact_tasks(refs),
                [
                    ParquetReaderStage(allow_empty=True),
                    self._writer(snapshot),
                ],
            )
            return {
                "level": "L1",
                "normalization_status": "completed",
                "eligible_for_training": False,
                "deduplication_status": "integration_pending",
                "decontamination_status": "eval_pending",
            }

        return self._execute(
            "nemo_merge_sources", {"input_artifact_ids": [ref.artifact_id for ref in refs]}, refs, apply
        )

    def _run(self, until: str) -> dict[str, Any]:
        from nemo_curator.core.client import RayClient

        if until not in {"ingest", "normalize", "clean"}:
            msg = "The NeMo composition currently stops at ingest/normalize/clean; Marin dedup integration is pending"
            raise ContractError(msg)
        if self.l1_refs and until == "ingest":
            msg = "Fixed L1 inputs are already normalized; use normalize or clean, not the L0 ingest boundary"
            raise ContractError(msg)
        sources = [] if self.l1_refs else self.config["sources"]
        if sum(Path(name).stat().st_size for source in sources for name in source["files"]) > self.max_input_bytes:
            msg = "Input exceeds the current coordinator byte bound"
            raise ContractError(msg)
        inventories = [source_inventory(source) for source in sources]
        raw_refs = [self._ingest(source, inventory) for source, inventory in zip(sources, inventories, strict=True)]
        if until == "ingest":
            return {
                **self._finish(raw_refs, "stopped_after_ingest"),
                "eligible_for_training": False,
                "next_stage": "normalize",
            }
        normalized, cleaned = [], []
        with RayClient(include_dashboard=False):
            if self.l1_refs:
                normalized.extend(self.l1_refs)
                if until == "clean":
                    for index, ref in enumerate(self.l1_refs):
                        source_id = self.store.verify(ref)["metadata"].get("source_id", f"fixed_l1_{index}")
                        cleaned.append(self._clean({"source_id": source_id}, ref))
            for source, raw in zip(sources, raw_refs, strict=True):
                ref = self._normalize(source, raw)
                normalized.append(ref)
                if until == "clean":
                    cleaned.append(self._clean(source, ref))
            refs = [self._merge(tuple(cleaned))] if until == "clean" else normalized
        result = self._finish(
            refs, "marin_workflow_integration_pending" if until == "clean" else "stopped_after_normalize"
        )
        return {
            **result,
            "eligible_for_training": False,
            "next_stage": "marin_dedup_workflow" if until == "clean" else "clean",
            "pending_extensions": {
                slot: [f"{binding.spec.name}@{binding.spec.version}" for binding in bindings]
                for slot, bindings in self.components.items()
                if slot not in ACTIVE_SLOTS and bindings
            },
        }
