# SPDX-License-Identifier: Apache-2.0
"""Queries read committed evidence, including records in rejected/error channels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .contracts import ArtifactRef, ContractError

if TYPE_CHECKING:
    from .artifacts import ArtifactStore


def trace_record(store: ArtifactStore, artifact_id: str, record_id: str) -> dict[str, Any]:
    visited: set[tuple[str, str]] = set()

    def walk(ref: ArtifactRef, identity: str) -> dict[str, Any]:
        key = (ref.artifact_id, identity)
        if key in visited:
            return {"artifact_id": ref.artifact_id, "record_id": identity, "already_visited": True}
        visited.add(key)
        manifest = store.verify(ref)
        records = {
            channel: [row for row in store.read_rows(ref, channel) if row.get("trace_record_id") == identity]
            for channel in ("data", "rejected", "errors", "attributes", "decisions")
        }
        parents = {item["artifact_id"]: ArtifactRef(**item) for item in manifest["inputs"]}
        edges = [row for row in store.read_rows(ref, "lineage") if row.get("output_record_id") == identity]
        if any(edge["input_artifact_id"] not in parents for edge in edges):
            msg = "Lineage refers to an undeclared input artifact"
            raise ContractError(msg)
        return {
            "artifact_id": ref.artifact_id,
            "record_id": identity,
            "operation": manifest["operation"],
            "metadata": manifest["metadata"],
            "records": records,
            "relations": edges,
            "parents": [walk(parents[edge["input_artifact_id"]], edge["input_record_id"]) for edge in edges],
        }

    return walk(store.resolve(artifact_id), record_id)


def compare_artifacts(store: ArtifactStore, left_id: str, right_id: str) -> dict[str, Any]:
    left_ref, right_ref = store.resolve(left_id), store.resolve(right_id)
    if any(store.verify(ref)["metadata"].get("artifact_kind", "corpus") != "corpus" for ref in (left_ref, right_ref)):
        msg = "Record comparison consumes corpus artifacts; inspect report/attribute tables separately"
        raise ContractError(msg)
    left = {r["trace_record_id"]: r for r in store.read_rows(left_ref)}
    right = {r["trace_record_id"]: r for r in store.read_rows(right_ref)}
    return {
        "left": left_ref.to_dict(),
        "right": right_ref.to_dict(),
        "added_record_ids": sorted(right.keys() - left.keys()),
        "removed_record_ids": sorted(left.keys() - right.keys()),
        "changed_record_ids": sorted(key for key in left.keys() & right.keys() if left[key] != right[key]),
        "evaluation_status": "not_an_effectiveness_evaluation",
    }
