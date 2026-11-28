# SPDX-License-Identifier: Apache-2.0
"""Linux Curator stages; workers emit receipts and the coordinator commits once."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from nemo_curator.stages.base import ProcessingStage
from nemo_curator.tasks import DocumentBatch, FileGroupTask

from .contracts import PROTECTED_COLUMNS, ContractError
from .fragments import FragmentContext, write_fragment


@dataclass
class TrackedParquetShardWriter(ProcessingStage[DocumentBatch, FileGroupTask]):
    attempt_root: str
    application_id: str
    attempt_id: str
    input_artifact_id: str
    channel: str = "data"
    name: str = "project_tracked_parquet_shard_writer"

    def inputs(self) -> tuple[list[str], list[str]]:
        return ["data"], sorted(PROTECTED_COLUMNS | {"text"})

    def outputs(self) -> tuple[list[str], list[str]]:
        return ["data"], []

    def process(self, batch: DocumentBatch) -> FileGroupTask:
        if not batch.task_id:
            msg = "A Curator task must have its framework-assigned task_id"
            raise ContractError(msg)
        table = batch.to_pyarrow()
        context = FragmentContext(
            Path(self.attempt_root), self.application_id, self.attempt_id, self.input_artifact_id, self.channel
        )
        receipt = write_fragment(context, str(batch.task_id), table)
        return FileGroupTask(
            dataset_name=batch.dataset_name,
            data=[str(receipt.parent / "data.parquet")],
            _metadata={**batch._metadata, "format": "parquet", "project_fragment_receipt": str(receipt)},
        )
