# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: S101, PLR2004
"""Real artifact boundaries for document transforms, admission and immutable Pool publication."""

from __future__ import annotations

import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import xxhash

from curator_pretrain.artifacts import ArtifactStore, _json_new, table_from_rows
from curator_pretrain.contracts import ArtifactRef, ContractError, file_sha256, new_id
from curator_pretrain.workflow_artifacts import (
    merge_documents,
    publish_pool,
    publish_pool_identity_validation,
    split_source,
    verify_pool,
)

if TYPE_CHECKING:
    from typing import Any

    from curator_pretrain.artifacts import Snapshot


@pytest.fixture
def store_run(tmp_path: Path) -> tuple[ArtifactStore, str]:
    store = ArtifactStore(tmp_path / "store")
    recipe = Path(__file__).resolve().parents[1]
    return store, store.create_run({}, recipe.parents[1], recipe)


def _attempt(store: ArtifactStore, run_id: str, *inputs: ArtifactRef) -> Snapshot:
    return store.start_attempt(store.new_application(run_id, "workflow_artifact_test", {}, tuple(inputs)))


def _table(source: str, *numbers: int) -> pa.Table:
    return table_from_rows(
        [
            {
                "trace_record_id": f"record-{number}",
                "trace_source_snapshot_id": f"snapshot-{source}",
                "trace_source_id": source,
                "trace_content_hash": xxhash.xxh3_128_hexdigest(f"document {number}".encode()),
                "level": "L2",
                "text": f"document {number}",
            }
            for number in numbers
        ]
    )


def _documents(
    store: ArtifactStore, run_id: str, *tables: pa.Table, metadata: dict[str, Any] | None = None
) -> ArtifactRef:
    snapshot = _attempt(store, run_id)
    for table in tables:
        path = store.root.parent / f"{new_id('fixture')}.parquet"
        pq.write_table(table, path, compression="zstd")
        snapshot.import_parquet("data", path, file_sha256(path))
    return snapshot.commit(
        {
            "workflow_kind": "documents",
            "decontamination_status": "completed",
            "eval_manifest_sha256": "e" * 64,
            **(metadata or {}),
        }
    )


def _approval(
    store: ArtifactStore,
    run_id: str,
    document: ArtifactRef,
    *,
    report_changes: dict[str, Any] | None = None,
    **metadata: object,
) -> ArtifactRef:
    report_snapshot = _attempt(store, run_id, document)
    report_metadata = {
        "workflow_kind": "evaluation",
        "candidate_artifact_id": document.artifact_id,
        "eval_manifest_sha256": "e" * 64,
        "metrics": {"held_out_loss_delta": -0.01},
        **(report_changes or {}),
    }
    _json_new(report_snapshot.work / "raw" / "evaluation.json", report_metadata)
    report = report_snapshot.commit(report_metadata)
    snapshot = _attempt(store, run_id, document, report)
    result = {
        "decision": "approved",
        "candidate_artifact_id": document.artifact_id,
        "report_artifact_id": report.artifact_id,
        "decision_policy_version": "test-policy-v1",
        **metadata,
    }
    _json_new(snapshot.work / "raw" / "decision.json", result)
    return snapshot.commit(result)


def _pool(
    store: ArtifactStore,
    run_id: str,
    documents: tuple[ArtifactRef, ...],
    decisions: tuple[ArtifactRef, ...],
    previous: ArtifactRef | None = None,
) -> ArtifactRef:
    snapshot = _attempt(store, run_id, *documents, *decisions, *((previous,) if previous else ()))
    return snapshot.commit(publish_pool(snapshot, documents, decisions, previous))


def _data_paths(store: ArtifactStore, ref: ArtifactRef) -> list[Path]:
    return sorted((store.root / ref.relative_path / "data").glob("*.parquet"))


def test_merge_preserves_complete_shard_bytes_and_real_lineage(store_run: tuple[ArtifactStore, str]) -> None:
    store, run_id = store_run
    first = _documents(store, run_id, _table("first", 0, 1), _table("first"))
    second = _documents(store, run_id, _table("second", 2))
    snapshot = _attempt(store, run_id, first, second)
    metadata = merge_documents(snapshot, (first, second))
    merged = snapshot.commit(metadata)

    assert metadata["records"] == 3
    assert metadata["coordinator_record_limit"] is None
    assert metadata["eligible_for_training"] is False
    assert [file_sha256(path) for path in _data_paths(store, merged)] == [
        file_sha256(path) for parent in (first, second) for path in _data_paths(store, parent)
    ]
    assert [row["trace_record_id"] for row in store.read_rows(merged)] == ["record-0", "record-1", "record-2"]
    lineage = store.read_rows(merged, "lineage")
    assert {(row["input_artifact_id"], row["input_record_id"]) for row in lineage} == {
        (first.artifact_id, "record-0"),
        (first.artifact_id, "record-1"),
        (second.artifact_id, "record-2"),
    }
    assert all(row["output_artifact_id"] == merged.artifact_id for row in lineage)


def test_merge_empty_and_duplicate_record_boundaries(store_run: tuple[ArtifactStore, str]) -> None:
    store, run_id = store_run
    snapshot = _attempt(store, run_id)
    empty = snapshot.commit(merge_documents(snapshot, ()))
    assert store.verify(empty)["counts"]["data"] == 0
    assert len(_data_paths(store, empty)) == 1

    first = _documents(store, run_id, _table("first", 0))
    second = _documents(store, run_id, _table("second", 0))
    snapshot = _attempt(store, run_id, first, second)
    with pytest.raises(ContractError, match="unique across"):
        merge_documents(snapshot, (first, second))
    assert not (store.root / snapshot.application.relative_path).exists()


def test_merge_requires_exact_declared_inputs(store_run: tuple[ArtifactStore, str]) -> None:
    store, run_id = store_run
    document = _documents(store, run_id, _table("first", 0))
    with pytest.raises(ContractError, match="declared"):
        merge_documents(_attempt(store, run_id), (document,))


def test_merge_rechecks_parent_after_copy(
    store_run: tuple[ArtifactStore, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    store, run_id = store_run
    document = _documents(store, run_id, _table("first", 0))
    snapshot = _attempt(store, run_id, document)
    original = snapshot.import_parquet

    def corrupt_after_import(channel: str, source: Path, checksum: str) -> None:
        original(channel, source, checksum)
        source.write_bytes(source.read_bytes() + b"changed-after-import")

    monkeypatch.setattr(snapshot, "import_parquet", corrupt_after_import)
    with pytest.raises(ContractError, match="payload mismatch"):
        merge_documents(snapshot, (document,))
    assert not (store.root / snapshot.application.relative_path).exists()


def test_document_transforms_honor_configured_coordinator_limit(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path / "store")
    recipe = Path(__file__).resolve().parents[1]
    run_id = store.create_run({"limits": {"max_records": 1}}, recipe.parents[1], recipe)
    document = _documents(store, run_id, _table("source", 0, 1))
    for transform in (
        lambda snapshot: merge_documents(snapshot, (document,)),
        lambda snapshot: split_source(snapshot, document, "source"),
    ):
        with pytest.raises(ContractError, match="coordinator record limit"):
            transform(_attempt(store, run_id, document))


def test_split_retains_arrow_types_metadata_and_empty_shards(store_run: tuple[ArtifactStore, str]) -> None:
    store, run_id = store_run
    first = _table("first", 0, 1).append_column("binary_payload", pa.array([b"\xff\x00", b"\x80"], pa.binary()))
    first = first.append_column("decimal_payload", pa.array([Decimal("1.23"), Decimal("4.56")], pa.decimal128(8, 2)))
    first = first.append_column(
        "nested", pa.array([{"text": "nested"}, {"text": None}], pa.struct([("text", pa.string())]))
    )
    first = first.append_column("category", pa.array(["a", "b"]).dictionary_encode())
    first = first.replace_schema_metadata({b"source_metadata": b"preserved"})
    second = _table("second", 2).append_column("binary_payload", pa.array([b"\x01"], pa.binary()))
    parent = _documents(store, run_id, first, second)
    snapshot = _attempt(store, run_id, parent)
    selected = snapshot.commit(split_source(snapshot, parent, "first"))
    paths = _data_paths(store, selected)

    assert len(paths) == 2
    actual = pq.read_table(paths[0])
    assert actual.equals(first, check_metadata=True)
    assert pq.read_table(paths[1]).schema.equals(second.schema, check_metadata=True)
    assert pq.read_table(paths[1]).num_rows == 0
    assert store.verify(selected)["metadata"]["records"] == 2
    assert {row["input_record_id"] for row in store.read_rows(selected, "lineage")} == {"record-0", "record-1"}

    empty_snapshot = _attempt(store, run_id, parent)
    empty = empty_snapshot.commit(split_source(empty_snapshot, parent, "missing-source"))
    assert store.verify(empty)["counts"]["data"] == 0
    assert len(_data_paths(store, empty)) == 2


@pytest.mark.parametrize("invalid_text", [None, 42])
def test_merge_and_split_reject_invalid_text(store_run: tuple[ArtifactStore, str], invalid_text: object) -> None:
    store, run_id = store_run
    table = _table("first", 0)
    values = pa.array([invalid_text], type=pa.string() if invalid_text is None else pa.int64())
    table = table.set_column(table.schema.get_field_index("text"), "text", values)
    parent = _documents(store, run_id, table)
    with pytest.raises(ContractError, match="Document text"):
        merge_documents(_attempt(store, run_id, parent), (parent,))
    with pytest.raises(ContractError, match="Document text"):
        split_source(_attempt(store, run_id, parent), parent, "first")


def test_pool_is_reference_only_and_previous_pool_remains_immutable(store_run: tuple[ArtifactStore, str]) -> None:
    store, run_id = store_run
    first = _documents(store, run_id, _table("first", 0))
    first_decision = _approval(store, run_id, first)
    old = _pool(store, run_id, (first,), (first_decision,))
    old_payload = store.root / old.relative_path / "raw" / "pool.json"
    old_checksum = file_sha256(old_payload)
    second = _documents(store, run_id, _table("second", 1))
    second_decision = _approval(store, run_id, second)
    current = _pool(store, run_id, (second, first), (second_decision, first_decision), old)
    metadata = verify_pool(store, current)

    assert metadata["documents"] == [first.to_dict(), second.to_dict()]
    assert metadata["decisions"] == [first_decision.to_dict(), second_decision.to_dict()]
    assert metadata["eligible_for_training"] is True
    assert metadata["previous_pool"] == old.to_dict()
    assert not (store.root / current.relative_path / "data").exists()
    assert json.loads((store.root / current.relative_path / "raw" / "pool.json").read_text()) == metadata
    assert file_sha256(old_payload) == old_checksum
    assert verify_pool(store, old)["documents"] == [first.to_dict()]
    proof = json.loads((store.root / current.relative_path / "raw/record_identity_validation.json").read_text())
    assert proof["documents"] == [first.to_dict(), second.to_dict()]
    assert proof["records"] == 2


@pytest.mark.parametrize("historical", [False, True])
def test_pool_shared_gate_rejects_duplicate_record_ids(store_run: tuple[ArtifactStore, str], historical: bool) -> None:
    store, run_id = store_run
    first = _documents(store, run_id, _table("first", 0))
    second = _documents(store, run_id, _table("second", 0))
    decisions = (_approval(store, run_id, first), _approval(store, run_id, second))
    previous = _pool(store, run_id, (first,), (decisions[0],)) if historical else None
    documents = (second,) if historical else (first, second)
    selected = (decisions[1],) if historical else decisions
    snapshot = _attempt(store, run_id, *documents, *selected, *((previous,) if previous else ()))
    with pytest.raises(ContractError, match="unique across all input shards"):
        publish_pool(snapshot, documents, selected, previous)
    assert not (snapshot.work / "raw/pool.json").exists()
    assert not (store.root / snapshot.application.relative_path / "_SUCCESS").exists()
    if previous:
        assert verify_pool(store, previous)["documents"] == [first.to_dict()]


@pytest.mark.parametrize("collides_with_history", [False, True])
def test_pool_publication_after_admission_checks_source_partitions_against_history(
    store_run: tuple[ArtifactStore, str], collides_with_history: bool
) -> None:
    from curator_pretrain.workflow_partition import partition_sources, verify_source_partitions

    store, run_id = store_run
    history = _documents(store, run_id, _table("history", 0))
    history_decision = _approval(store, run_id, history)
    previous = _pool(store, run_id, (history,), (history_decision,))
    old_manifest = store.verify(previous)
    parent = _documents(store, run_id, _table("candidate", 0 if collides_with_history else 1))
    sources = ({"source_id": "candidate", "revision": "v1"},)
    partition = _attempt(store, run_id, parent)
    index = partition.commit(partition_sources(partition, parent, sources))
    candidate = verify_source_partitions(store, index, sources, parent)["candidate"]
    assert candidate is not None
    # Completed report/approval artifacts model the CPT team's existing evidence, not a training run.
    approval = _approval(store, run_id, candidate)
    assert store.verify(approval)["metadata"]["decision"] == "approved"
    app = store.new_application(run_id, "publish_after_admission", {}, (candidate, approval, previous))
    snapshot = store.start_attempt(app)
    if collides_with_history:
        applications = sorted((store.root / "runs" / run_id / "applications").glob("*/application.json"))
        for number in range(2):
            attempt = snapshot if number == 0 else store.start_attempt(app)
            with pytest.raises(ContractError, match="unique across all input shards"):
                publish_pool(attempt, (candidate,), (approval,), previous)
            assert not (attempt.work / "raw/pool.json").exists()
        assert not (store.root / app.relative_path / "_SUCCESS").exists()
        assert list(store.root.glob("artifacts/*/raw/pool.json")) == [
            store.root / previous.relative_path / "raw/pool.json"
        ]
        assert sorted((store.root / "runs" / run_id / "applications").glob("*/application.json")) == applications
    else:
        published = snapshot.commit(publish_pool(snapshot, (candidate,), (approval,), previous))
        metadata = verify_pool(store, published)
        assert metadata["documents"] == [history.to_dict(), candidate.to_dict()]
        proof = json.loads((store.root / published.relative_path / "raw/record_identity_validation.json").read_text())
        assert proof["documents"] == metadata["documents"]
        assert proof["records"] == 2
    assert store.verify(previous) == old_manifest


def test_pool_reuses_exact_identity_proof_without_rebuilding_registry(
    store_run: tuple[ArtifactStore, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from curator_pretrain.workflow_partition import RecordIdentityIndex

    store, run_id = store_run
    document = _documents(store, run_id, _table("source", 0))
    decision = _approval(store, run_id, document)
    proof_snapshot = _attempt(store, run_id, document)
    proof = proof_snapshot.commit(publish_pool_identity_validation(proof_snapshot, (document,)))
    snapshot = _attempt(store, run_id, document, decision, proof)

    def no_second_scan(_self: RecordIdentityIndex, _batch: pa.RecordBatch) -> list[str]:
        pytest.fail("A matching sealed identity proof must bypass another registry scan")

    monkeypatch.setattr(RecordIdentityIndex, "add", no_second_scan)
    pool = snapshot.commit(publish_pool(snapshot, (document,), (decision,), identity_validation=proof))
    assert verify_pool(store, pool)["documents"] == [document.to_dict()]
    assert (store.root / pool.relative_path / "raw/record_identity_validation.json").read_bytes() == (
        store.root / proof.relative_path / "raw/record_identity_validation.json"
    ).read_bytes()


def test_pool_rejects_identity_proof_for_another_exact_document_set(store_run: tuple[ArtifactStore, str]) -> None:
    store, run_id = store_run
    first = _documents(store, run_id, _table("source", 0))
    second = _documents(store, run_id, _table("source", 0))
    decision = _approval(store, run_id, second)
    proof_snapshot = _attempt(store, run_id, first)
    proof = proof_snapshot.commit(publish_pool_identity_validation(proof_snapshot, (first,)))
    snapshot = _attempt(store, run_id, second, decision, proof)
    with pytest.raises(ContractError, match="exact final document references"):
        publish_pool(snapshot, (second,), (decision,), identity_validation=proof)
    assert not (snapshot.work / "raw/pool.json").exists()


def test_pool_allows_framework_execution_mode_but_rejects_other_metadata_drift(
    store_run: tuple[ArtifactStore, str],
) -> None:
    store, run_id = store_run
    document = _documents(store, run_id, _table("source", 0))
    decision = _approval(store, run_id, document)
    snapshot = _attempt(store, run_id, document, decision)
    metadata = publish_pool(snapshot, (document,), (decision,))
    pool = snapshot.commit({"execution_mode": "corpus_workflow", **metadata})
    assert verify_pool(store, pool)["execution_mode"] == "corpus_workflow"

    snapshot = _attempt(store, run_id, document, decision)
    metadata = publish_pool(snapshot, (document,), (decision,))
    changed = snapshot.commit({**metadata, "unpublished_extra_field": True})
    with pytest.raises(ContractError, match="reference list differs"):
        verify_pool(store, changed)


@pytest.mark.parametrize(
    ("decision_metadata", "document_metadata", "empty", "error"),
    [
        ({"decision": "rejected"}, {}, False, "approved decision"),
        ({"decision": "pending"}, {}, False, "approved decision"),
        ({"candidate_artifact_id": "different-candidate"}, {}, False, "exact candidate"),
        ({"report_artifact_id": "undeclared-report"}, {}, False, "declared evaluation report"),
        ({"decision_policy_version": ""}, {}, False, "versioned decision policy"),
        ({}, {"decontamination_status": "pending"}, False, "decontamination"),
        ({}, {}, True, "nonempty"),
    ],
)
def test_pool_rejects_missing_admission_gates(
    store_run: tuple[ArtifactStore, str],
    decision_metadata: dict[str, Any],
    document_metadata: dict[str, Any],
    empty: bool,
    error: str,
) -> None:
    store, run_id = store_run
    document = _documents(store, run_id, _table("source", *((0,) if not empty else ())), metadata=document_metadata)
    decision = _approval(store, run_id, document, **decision_metadata)
    snapshot = _attempt(store, run_id, document, decision)
    with pytest.raises(ContractError, match=error):
        publish_pool(snapshot, (document,), (decision,))
    assert not (snapshot.work / "raw").exists()


def test_pool_requires_declared_decisions_and_matching_cardinality(store_run: tuple[ArtifactStore, str]) -> None:
    store, run_id = store_run
    document = _documents(store, run_id, _table("source", 0))
    decision = _approval(store, run_id, document)
    with pytest.raises(ContractError, match="declared"):
        publish_pool(_attempt(store, run_id, document), (document,), (decision,))
    with pytest.raises(ContractError, match="one admission decision"):
        publish_pool(_attempt(store, run_id, document), (document,), ())


@pytest.mark.parametrize(
    "changes",
    [
        {"workflow_kind": "checkpoint"},
        {"candidate_artifact_id": "other-candidate"},
        {"eval_manifest_sha256": "a" * 64},
        {"metrics": {}},
    ],
)
def test_pool_rejects_unbound_or_empty_evaluation_reports(
    store_run: tuple[ArtifactStore, str], changes: dict[str, Any]
) -> None:
    store, run_id = store_run
    document = _documents(store, run_id, _table("source", 0))
    decision = _approval(store, run_id, document, report_changes=changes)
    snapshot = _attempt(store, run_id, document, decision)
    with pytest.raises(ContractError, match="Admission report"):
        publish_pool(snapshot, (document,), (decision,))
    assert not (snapshot.work / "raw").exists()


def test_pool_rejects_approval_without_a_report(store_run: tuple[ArtifactStore, str]) -> None:
    store, run_id = store_run
    document = _documents(store, run_id, _table("source", 0))
    snapshot = _attempt(store, run_id, document)
    metadata = {"decision": "approved", "candidate_artifact_id": document.artifact_id}
    _json_new(snapshot.work / "raw" / "decision.json", metadata)
    decision = snapshot.commit(metadata)
    with pytest.raises(ContractError, match="declared evaluation report"):
        _pool(store, run_id, (document,), (decision,))


def test_verify_pool_rejects_undeclared_reference_list(store_run: tuple[ArtifactStore, str]) -> None:
    store, run_id = store_run
    document = _documents(store, run_id, _table("source", 0))
    decision = _approval(store, run_id, document)
    metadata = {
        "workflow_kind": "pool",
        "eligible_for_training": True,
        "documents": [document.to_dict()],
        "decisions": [decision.to_dict()],
        "previous_pool": None,
    }
    fabricated = _attempt(store, run_id)
    _json_new(fabricated.work / "raw" / "pool.json", metadata)
    ref = fabricated.commit(metadata)
    with pytest.raises(ContractError, match="declared inputs or inherited"):
        verify_pool(store, ref)


def test_verify_pool_rechecks_nested_document_files(store_run: tuple[ArtifactStore, str]) -> None:
    store, run_id = store_run
    document = _documents(store, run_id, _table("source", 0))
    decision = _approval(store, run_id, document)
    old = _pool(store, run_id, (document,), (decision,))
    current = _pool(store, run_id, (), (), old)
    path = _data_paths(store, document)[0]
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ContractError, match="payload mismatch"):
        verify_pool(store, current)


def test_pool_history_verification_bounds_full_scans_per_reference(store_run: tuple[ArtifactStore, str]) -> None:
    store, run_id = store_run
    document = _documents(store, run_id, _table("source", 0))
    decision = _approval(store, run_id, document)
    first = _pool(store, run_id, (document,), (decision,))
    second = _pool(store, run_id, (), (), first)
    third = _pool(store, run_id, (), (), second)
    with patch.object(store, "verify", wraps=store.verify) as verified:
        metadata = verify_pool(store, third)
    counts = Counter(call.args[0] for call in verified.call_args_list)
    assert counts[document] == 2
    assert set(counts.values()) == {2}
    assert metadata["documents"] == [document.to_dict()]
