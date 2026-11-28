# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: S101, PLR2004, ANN401
"""Real source partition artifacts, bounded scans, recovery, and schema preservation."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from curator_pretrain.artifacts import ArtifactStore, Snapshot, _json_new
from curator_pretrain.contracts import ArtifactRef, ContractError, file_sha256, new_id
from curator_pretrain.workflow_artifacts import merge_documents, split_source
from curator_pretrain.workflow_partition import partition_sources, verify_source_partitions


@pytest.fixture
def store_run(tmp_path: Path) -> tuple[ArtifactStore, str]:
    store = ArtifactStore(tmp_path / "store")
    recipe = Path(__file__).resolve().parents[1]
    return store, store.create_run({}, recipe.parents[1], recipe)


def _attempt(store: ArtifactStore, run_id: str, *inputs: ArtifactRef) -> Snapshot:
    return store.start_attempt(store.new_application(run_id, new_id("partition-test"), {}, tuple(inputs)))


def _table(start: int, count: int, *, sources: tuple[str, ...] = ("one", "two")) -> pa.Table:
    numbers = range(start, start + count)
    return pa.table(
        {
            "trace_record_id": [f"record-{number}" for number in numbers],
            "trace_source_snapshot_id": ["snapshot-original"] * count,
            "trace_source_id": [sources[number % len(sources)] for number in numbers],
            "trace_content_hash": [f"hash-{number}" for number in numbers],
            "level": ["L2"] * count,
            "text": [f"document {number}" for number in numbers],
        }
    )


def _documents(store: ArtifactStore, run_id: str, *tables: pa.Table) -> ArtifactRef:
    snapshot = _attempt(store, run_id)
    for table in tables:
        path = store.root.parent / f"{new_id('table')}.parquet"
        pq.write_table(table, path, compression="zstd")
        snapshot.import_parquet("data", path, file_sha256(path))
    return snapshot.commit(
        {
            "workflow_kind": "documents",
            "decontamination_status": "completed",
            "eval_manifest_sha256": "e" * 64,
        }
    )


def _sources(*names: str) -> tuple[dict[str, Any], ...]:
    return tuple({"source_id": name, "revision": f"{name}-v1"} for name in names)


def test_partitions_scan_once_preserve_schema_and_only_hash_parent_constant_times(
    store_run: tuple[ArtifactStore, str],
) -> None:
    store, run_id = store_run
    table = _table(0, 30)
    table = table.append_column("trace_source_revision", pa.array(["one-v1", "two-v1"] * 15))
    table = table.append_column("binary", pa.array([bytes([number]) for number in range(30)]))
    table = table.append_column("decimal", pa.array([Decimal("1.23")] * 30, pa.decimal128(8, 2)))
    table = table.append_column("category", pa.array(["x", "y"] * 15).dictionary_encode())
    table = table.replace_schema_metadata({b"corpus": b"typed-v1"})
    parent = _documents(store, run_id, table.slice(0, 10), table.slice(10, 10), table.slice(20, 10))
    snapshot = _attempt(store, run_id, parent)
    parent_folder = store.root / parent.relative_path / "data"
    original_parquet = pq.ParquetFile
    original_verify = ArtifactStore.verify
    counts: Counter[str] = Counter()

    class CountedParquet:
        def __init__(self, path: Path | str, *args: Any, **kwargs: Any):
            self.path = Path(path)
            self.parquet = original_parquet(path, *args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self.parquet, name)

        def iter_batches(self, *args: Any, **kwargs: Any) -> Any:
            for batch in self.parquet.iter_batches(*args, **kwargs):
                if self.path.parent == parent_folder and kwargs.get("columns") is None:
                    counts["parent_rows_decoded"] += batch.num_rows
                yield batch

    def counted_verify(instance: ArtifactStore, ref: ArtifactRef) -> dict[str, Any]:
        if ref == parent:
            counts["parent_verified"] += 1
        return original_verify(instance, ref)

    sources = _sources("one", "two", "filtered")
    with patch.object(pq, "ParquetFile", CountedParquet), patch.object(ArtifactStore, "verify", counted_verify):
        metadata = partition_sources(snapshot, parent, sources, maximum_open_writers=1)
    assert counts == {"parent_rows_decoded": 30, "parent_verified": 3}
    index = snapshot.commit({**metadata, "execution_mode": "corpus_workflow"})
    children = verify_source_partitions(store, index, sources, parent)
    assert children["filtered"] is None
    assert metadata["sources"]["filtered"] == {"records": 0, "artifact": None, "revision": "filtered-v1"}
    assert not (store.root / index.relative_path / "data").exists()
    for source in ("one", "two"):
        ref = children[source]
        assert ref is not None
        child = store.verify(ref)
        paths = sorted((store.root / ref.relative_path / "data").glob("*.parquet"))
        assert paths
        assert all(pq.ParquetFile(path).metadata.num_rows > 0 for path in paths)
        actual = pa.concat_tables([pq.read_table(path) for path in paths])
        assert actual.schema.equals(table.schema, check_metadata=True)
        assert actual.to_pylist() == [row for row in table.to_pylist() if row["trace_source_id"] == source]
        assert child["counts"] == {"data": 15, "lineage": 15}
        lineage = store.read_rows(ref, "lineage")
        assert all(row["input_artifact_id"] == parent.artifact_id for row in lineage)
        assert all(row["output_artifact_id"] == ref.artifact_id for row in lineage)
        assert child["metadata"]["eval_manifest_sha256"] == "e" * 64


def test_over_100k_documents_merge_partition_and_split_without_default_cap(
    store_run: tuple[ArtifactStore, str],
) -> None:
    store, run_id = store_run
    parent = _documents(store, run_id, _table(0, 100_001))
    merged_snapshot = _attempt(store, run_id, parent)
    merged = merged_snapshot.commit(merge_documents(merged_snapshot, (parent,)))
    assert store.verify(merged)["counts"] == {"data": 100_001, "lineage": 100_001}
    assert len(list((store.root / merged.relative_path / "lineage").glob("*.parquet"))) == 2
    snapshot = _attempt(store, run_id, parent)
    metadata = partition_sources(snapshot, parent, _sources("one", "two"))
    assert metadata["records"] == 100_001
    assert metadata["coordinator_record_limit"] is None
    index = snapshot.commit(metadata)
    children = verify_source_partitions(store, index, _sources("one", "two"), parent)
    assert sum(store.verify(ref)["counts"]["data"] for ref in children.values() if ref is not None) == 100_001
    split_snapshot = _attempt(store, run_id, parent)
    split = split_snapshot.commit(split_source(split_snapshot, parent, "one"))
    assert store.verify(split)["counts"] == {"data": 50_001, "lineage": 50_001}


@pytest.mark.parametrize("problem", ["duplicate", "unknown_source", "null_text", "wrong_revision"])
def test_invalid_rows_never_publish_partial_source_children(
    store_run: tuple[ArtifactStore, str],
    problem: str,
) -> None:
    store, run_id = store_run
    first = _table(0, 1024)
    last = _table(0 if problem == "duplicate" else 1024, 1)
    if problem == "unknown_source":
        last = last.set_column(
            last.schema.get_field_index("trace_source_id"), "trace_source_id", pa.array(["unknown"])
        )
    if problem == "null_text":
        last = last.set_column(last.schema.get_field_index("text"), "text", pa.array([None], pa.string()))
    if problem == "wrong_revision":
        last = last.append_column("trace_source_revision", pa.array(["another-version"]))
    parent = _documents(store, run_id, first, last)
    snapshot = _attempt(store, run_id, parent)
    with pytest.raises(ContractError):
        partition_sources(snapshot, parent, _sources("one", "two"), shard_rows=512)
    assert len(list((store.root / "catalog").glob("*.json"))) == 1
    assert not (snapshot.work / "raw" / "source_partitions.json").exists()
    assert not (snapshot.work / "_SUCCESS").exists()


def test_explicit_record_limit_remains_enforced(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "store")
    recipe = Path(__file__).resolve().parents[1]
    run_id = store.create_run({"limits": {"max_records": 2}}, recipe.parents[1], recipe)
    parent = _documents(store, run_id, _table(0, 3))
    snapshot = _attempt(store, run_id, parent)
    with pytest.raises(ContractError, match="coordinator record limit"):
        partition_sources(snapshot, parent, _sources("one", "two"))


def test_empty_corpus_creates_only_reference_index(store_run: tuple[ArtifactStore, str]) -> None:
    store, run_id = store_run
    # A typed empty fragment still validates its protected schema.
    parent = _documents(store, run_id, _table(0, 1).slice(0, 0))
    snapshot = _attempt(store, run_id, parent)
    index = snapshot.commit(partition_sources(snapshot, parent, _sources("one", "two")))
    assert verify_source_partitions(store, index, _sources("one", "two"), parent) == {"one": None, "two": None}
    assert len(list((store.root / "catalog").glob("*.json"))) == 2


def test_restored_index_rejects_missing_or_mutated_child(store_run: tuple[ArtifactStore, str]) -> None:
    store, run_id = store_run
    parent = _documents(store, run_id, _table(0, 4))
    snapshot = _attempt(store, run_id, parent)
    sources = _sources("one", "two")
    metadata = partition_sources(snapshot, parent, sources)
    index = snapshot.commit(metadata)
    children = verify_source_partitions(store, index, sources, parent)
    child = children["one"]
    assert child is not None
    path = next((store.root / child.relative_path / "data").glob("*.parquet"))
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ContractError, match="payload mismatch"):
        verify_source_partitions(store, index, sources, parent)


def test_new_index_cannot_adopt_children_from_another_attempt(store_run: tuple[ArtifactStore, str]) -> None:
    store, run_id = store_run
    parent = _documents(store, run_id, _table(0, 4))
    sources = _sources("one", "two")
    snapshot = _attempt(store, run_id, parent)
    metadata = partition_sources(snapshot, parent, sources)
    snapshot.commit(metadata)
    other = _attempt(store, run_id, parent)
    _json_new(other.work / "raw" / "source_partitions.json", metadata)
    index = other.commit(metadata)
    with pytest.raises(ContractError, match="partition attempt"):
        verify_source_partitions(store, index, sources, parent)


def test_retry_leaves_partial_children_unreferenced_and_uses_new_attempt_bindings(
    store_run: tuple[ArtifactStore, str],
) -> None:
    store, run_id = store_run
    parent = _documents(store, run_id, _table(0, 4))
    sources = _sources("one", "two")
    snapshot = _attempt(store, run_id, parent)
    original_commit = Snapshot.commit
    orphaned: list[ArtifactRef] = []

    def fail_second_child(child: Snapshot, metadata: dict[str, Any]) -> ArtifactRef:
        if metadata.get("source_id") == "two":
            message = "interrupted before index publication"
            raise RuntimeError(message)
        ref = original_commit(child, metadata)
        orphaned.append(ref)
        return ref

    with patch.object(Snapshot, "commit", fail_second_child), pytest.raises(RuntimeError, match="interrupted"):
        partition_sources(snapshot, parent, sources)
    assert len(orphaned) == 1
    assert not (snapshot.work / "raw" / "source_partitions.json").exists()
    retry = store.start_attempt(snapshot.application)
    index = retry.commit(partition_sources(retry, parent, sources))
    children = verify_source_partitions(store, index, sources, parent)
    assert orphaned[0] not in children.values()
    operations = [
        store.load_application(run_id, path.parent.name).operation
        for path in (store.root / "runs" / run_id / "applications").glob("*/application.json")
    ]
    assert len(operations) == len(set(operations))


def test_import_checks_tracing_in_batches_and_checks_empty_schema(store_run: tuple[ArtifactStore, str]) -> None:
    store, run_id = store_run
    table = _table(0, 2050)
    path = store.root.parent / "fragment.parquet"
    pq.write_table(table, path)
    snapshot = _attempt(store, run_id)
    # Import must never decode a whole tracing column through ParquetFile.read().
    with patch.object(pq.ParquetFile, "read", side_effect=AssertionError("unbounded read")):
        snapshot.import_parquet("data", path, file_sha256(path))
    assert snapshot.counts["data"] == 2050
    pq.write_table(table.drop_columns(["trace_source_id"]).slice(0, 0), path)
    with pytest.raises(ContractError, match="protected tracing columns"):
        snapshot.import_parquet("data", path, file_sha256(path))
