# SPDX-License-Identifier: Apache-2.0
"""Worker receipts and coordinator-only publication for Curator text partitions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq

from .artifacts import CHANNELS, _json_new
from .contracts import PROTECTED_COLUMNS, ContractError, file_sha256, new_id

if TYPE_CHECKING:
    from pathlib import Path

    from .artifacts import Snapshot


@dataclass(frozen=True)
class FragmentContext:
    attempt_root: Path
    application_id: str
    attempt_id: str
    input_artifact_id: str
    channel: str = "data"


def write_fragment(context: FragmentContext, task_id: str, table: pa.Table) -> Path:
    if context.channel not in CHANNELS or not task_id or context.attempt_root.name != context.attempt_id:
        msg = "Invalid fragment identity or channel"
        raise ContractError(msg)
    if context.channel == "data" and not set(table.column_names).issuperset(PROTECTED_COLUMNS):
        msg = "Curator text output must preserve protected tracing columns"
        raise ContractError(msg)
    if "trace_record_id" not in table.column_names:
        msg = "A record fragment needs explicit business record IDs"
        raise ContractError(msg)
    identities = table["trace_record_id"].to_pylist()
    if any(not identity for identity in identities) or len(set(identities)) != len(identities):
        msg = "Business record IDs must be nonempty and unique within the fragment"
        raise ContractError(msg)
    folder = context.attempt_root / "fragments" / new_id("fragment")
    folder.mkdir(parents=True)
    payload = folder / "data.parquet"
    pq.write_table(table, payload, compression="zstd")
    receipt = {
        "application_id": context.application_id,
        "attempt_id": context.attempt_id,
        "input_artifact_id": context.input_artifact_id,
        "task_id": task_id,
        "channel": context.channel,
        "payload": "data.parquet",
        "sha256": file_sha256(payload),
        "rows": table.num_rows,
    }
    path = folder / "receipt.json"
    _json_new(path, receipt)
    return path


def adopt_fragments(  # noqa: C901
    snapshot: Snapshot, receipt_paths: list[Path], expected_task_ids: set[str], channel: str = "data"
) -> None:
    """The caller supplies the predeclared task plan, not the set of tasks that happened to return."""
    if channel not in {"data", "rejected", "errors"}:
        msg = "Automatic lineage adoption supports materialized record channels only"
        raise ContractError(msg)
    seen = set()
    receipts = []
    attempt_root = snapshot.work.parent.resolve()
    parents = {ref.artifact_id for ref in snapshot.application.inputs}
    for receipt_path in receipt_paths:
        path = receipt_path.resolve(strict=True)
        if not path.is_relative_to(attempt_root):
            msg = "Receipt belongs to another attempt"
            raise ContractError(msg)
        receipt = json.loads(path.read_text())
        if receipt["task_id"] in seen or receipt["task_id"] not in expected_task_ids:
            msg = "Duplicate or unexpected task receipt; choose one authoritative attempt per task"
            raise ContractError(msg)
        if (
            receipt["application_id"] != snapshot.application.application_id
            or receipt["attempt_id"] != snapshot.attempt_id
            or receipt["channel"] != channel
            or receipt["input_artifact_id"] not in parents
        ):
            msg = "Fragment identity, input or output channel mismatch"
            raise ContractError(msg)
        payload = (path.parent / receipt["payload"]).resolve(strict=True)
        if not payload.is_relative_to(path.parent) or file_sha256(payload) != receipt["sha256"]:
            msg = "Fragment payload does not match its receipt"
            raise ContractError(msg)
        if pq.ParquetFile(payload).metadata.num_rows != receipt["rows"]:
            msg = "Fragment count mismatch"
            raise ContractError(msg)
        seen.add(receipt["task_id"])
        receipts.append((receipt, payload))
    if seen != expected_task_ids:
        msg = "Expected partitions are missing; incomplete results cannot be committed"
        raise ContractError(msg)
    if not receipts:
        snapshot.write_rows(channel, [])
    _json_new(snapshot.work / f"fragment_plan-{channel}.json", {"expected_task_ids": sorted(expected_task_ids)})
    for receipt, payload in sorted(receipts, key=lambda item: item[0]["task_id"]):
        snapshot.import_parquet(channel, payload, receipt["sha256"])
        _json_new(snapshot.work / "receipts" / f"{new_id('receipt')}.json", receipt)
        for batch in pq.ParquetFile(payload).iter_batches(columns=["trace_record_id"]):
            snapshot.write_rows(
                "lineage",
                [
                    {
                        "input_artifact_id": receipt["input_artifact_id"],
                        "input_record_id": identity,
                        "output_artifact_id": snapshot.application.artifact_id,
                        "output_record_id": identity,
                        "output_role": channel,
                        "application_id": snapshot.application.application_id,
                        "relation": "derived_from",
                    }
                    for identity in batch["trace_record_id"].to_pylist()
                ],
            )
