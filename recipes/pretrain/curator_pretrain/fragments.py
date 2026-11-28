# SPDX-License-Identifier: Apache-2.0
"""Worker receipts and coordinator-only publication for Curator text partitions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq

from .artifacts import CHANNELS, _json_new, validate_tracing_columns
from .contracts import ContractError, file_sha256, new_id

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
    if context.channel == "data":
        validate_tracing_columns(table)
        if "text" not in table.column_names:
            msg = "A text shard cannot omit its document text"
            raise ContractError(msg)
    if "trace_record_id" not in table.column_names:
        msg = "A record fragment needs explicit business record IDs"
        raise ContractError(msg)
    identities = table["trace_record_id"].to_pylist()
    if any(not isinstance(identity, str) or not identity for identity in identities) or len(set(identities)) != len(
        identities
    ):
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


def _fragment_record_ids(payload: Path) -> set[str]:
    identities = pq.ParquetFile(payload).read(columns=["trace_record_id"])["trace_record_id"].to_pylist()
    distinct = set(identities)
    if any(not isinstance(identity, str) or not identity for identity in identities) or len(distinct) != len(
        identities
    ):
        msg = "Business records must be nonempty and unique within each partition"
        raise ContractError(msg)
    return distinct


def _parent_record_ids(snapshot: Snapshot, parent_id: str) -> set[str]:
    parent_ref = next(ref for ref in snapshot.application.inputs if ref.artifact_id == parent_id)
    identities: set[str] = set()
    for path in sorted((snapshot.store.root / parent_ref.relative_path / "data").glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(columns=["trace_record_id"]):
            identities.update(batch["trace_record_id"].to_pylist())
    return identities


def adopt_fragments(  # noqa: C901
    snapshot: Snapshot, receipt_paths: list[Path], expected_task_ids: set[str], channel: str = "data"
) -> None:
    """The caller supplies the predeclared task plan, not the set of tasks that happened to return."""
    if channel not in {"data", "rejected", "errors"}:
        msg = "Automatic lineage adoption supports materialized record channels only"
        raise ContractError(msg)
    seen = set()
    seen_records: set[str] = set()
    parent_records: dict[str, set[str]] = {}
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
        distinct = _fragment_record_ids(payload)
        if seen_records & distinct:
            msg = "Business records must be unique across all output partitions"
            raise ContractError(msg)
        parent_id = receipt["input_artifact_id"]
        if parent_id not in parent_records:
            parent_records[parent_id] = _parent_record_ids(snapshot, parent_id)
        if not distinct <= parent_records[parent_id]:
            msg = "Automatic passthrough lineage requires existing records in the declared parent data"
            raise ContractError(msg)
        seen_records.update(distinct)
        seen.add(receipt["task_id"])
        receipts.append((receipt, payload))
    if seen != expected_task_ids:
        msg = "Expected partitions are missing; incomplete results cannot be committed"
        raise ContractError(msg)
    _json_new(snapshot.work / f"fragment_plan-{channel}.json", {"expected_task_ids": sorted(expected_task_ids)})
    _import_fragments(snapshot, receipts, channel)


def _import_fragments(snapshot: Snapshot, receipts: list[tuple[dict[str, Any], Path]], channel: str) -> None:
    if not receipts:
        snapshot.write_rows(channel, [])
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
