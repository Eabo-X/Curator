# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: S101
"""Regression coverage for adopting source-normalization fragments."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import xxhash

from curator_pretrain import fragments
from curator_pretrain.artifacts import ArtifactStore, table_from_rows
from curator_pretrain.contracts import ContractError, digest, file_sha256
from curator_pretrain.fragments import FragmentContext, adopt_fragments, write_fragment

if TYPE_CHECKING:
    from typing import Any

    from curator_pretrain.artifacts import Snapshot
    from curator_pretrain.contracts import ArtifactRef


@dataclass(frozen=True)
class RawSource:
    ref: ArtifactRef
    payload: Path
    rows: list[dict[str, Any]]


@pytest.fixture
def store_run(tmp_path: Path) -> tuple[ArtifactStore, str]:
    store = ArtifactStore(tmp_path / "store")
    recipe = Path(__file__).resolve().parents[1]
    run_id = store.create_run({}, recipe.parents[1], recipe)
    return store, run_id


def _raw_source(store: ArtifactStore, run_id: str, label: str, texts: tuple[str | None, ...]) -> RawSource:
    source = store.root.parent / f"{label}.parquet"
    pq.write_table(pa.table({"text": pa.array(texts, type=pa.string())}), source)
    snapshot_id = f"snapshot-{label}"
    inventory = {
        "file_order": 0,
        "name": source.name,
        "bytes": source.stat().st_size,
        "sha256": file_sha256(source),
    }
    application = store.new_application(run_id, f"ingest:{label}", {})
    raw = store.start_attempt(application)
    relative_name = f"000000-{source.name}"
    raw.copy_raw(source, relative_name, inventory["sha256"])
    ref = raw.commit({"source_snapshot_id": snapshot_id, "source_id": label, "files": [inventory]})
    rows = []
    for index, text in enumerate(texts):
        locator = {"file_order": 0, "file": source.name, "row_group": 0, "row_index": index}
        row = {
            "trace_record_id": digest({"snapshot": snapshot_id, "locator": locator}),
            "trace_source_snapshot_id": snapshot_id,
            "trace_source_id": label,
            "trace_source_locator": json.dumps(locator, sort_keys=True),
            "level": "L1",
        }
        if text is None:
            row["reason_code"] = "missing_or_nonstring_text"
        else:
            row.update(text=text, trace_content_hash=xxhash.xxh3_128_hexdigest(text.encode("utf-8")))
        rows.append(row)
    return RawSource(ref, store.root / ref.relative_path / "raw" / relative_name, rows)


def _normalization_attempt(store: ArtifactStore, run_id: str, sources: list[RawSource]) -> Snapshot:
    application = store.new_application(run_id, "normalize", {}, tuple(source.ref for source in sources))
    return store.start_attempt(application)


def _receipt(snapshot: Snapshot, source: RawSource, row: dict[str, Any], task_id: str, channel: str = "data") -> Path:
    context = FragmentContext(
        attempt_root=snapshot.work.parent,
        application_id=snapshot.application.application_id,
        attempt_id=snapshot.attempt_id,
        input_artifact_id=source.ref.artifact_id,
        channel=channel,
    )
    return write_fragment(context, task_id, table_from_rows([row]))


def _assert_unpublished(snapshot: Snapshot, channel: str = "data") -> None:
    assert not (snapshot.work / f"fragment_plan-{channel}.json").exists()
    assert not (snapshot.work / channel).exists()
    assert not (snapshot.work / "receipts").exists()
    assert not (snapshot.work / "lineage").exists()


@pytest.mark.parametrize("partitions", [1, 4])
@pytest.mark.parametrize("parent_count", [1, 2])
def test_source_adoption_bounds_parent_verification_and_preserves_records(
    store_run: tuple[ArtifactStore, str], partitions: int, parent_count: int
) -> None:
    store, run_id = store_run
    sources = [
        _raw_source(store, run_id, f"source-{parent}", tuple(f"document-{index}" for index in range(partitions)))
        for parent in range(parent_count)
    ]
    snapshot = _normalization_attempt(store, run_id, sources)
    receipts, task_ids = [], set()
    for index in range(partitions):
        for parent, source in enumerate(sources):
            task_id = f"parent-{parent}-part-{index}"
            receipts.append(_receipt(snapshot, source, source.rows[index], task_id))
            task_ids.add(task_id)

    with patch.object(store, "verify", wraps=store.verify) as verify:
        adopt_fragments(snapshot, receipts, task_ids, source_normalization=True)
        verified = Counter(call.args[0].artifact_id for call in verify.call_args_list)
        assert verified == {source.ref.artifact_id: min(partitions, 2) for source in sources}

    result = snapshot.commit({"level": "L1"})
    rows = store.read_rows(result)
    expected = [row for source in sources for row in source.rows]
    assert sorted(rows, key=lambda row: row["trace_record_id"]) == sorted(
        expected, key=lambda row: row["trace_record_id"]
    )
    lineage = store.read_rows(result, "lineage")
    assert len(lineage) == len(expected)
    assert {
        (
            row["input_artifact_id"],
            row["input_record_id"],
            row["output_record_id"],
            row["output_role"],
            row["relation"],
        )
        for row in lineage
    } == {
        (source.ref.artifact_id, row["trace_record_id"], row["trace_record_id"], "data", "raw_record")
        for source in sources
        for row in source.rows
    }


def test_each_output_channel_revalidates_its_raw_parent(store_run: tuple[ArtifactStore, str]) -> None:
    store, run_id = store_run
    source = _raw_source(store, run_id, "source", ("first", "second", None, None))
    snapshot = _normalization_attempt(store, run_id, [source])

    for channel, rows in (("data", source.rows[:2]), ("errors", source.rows[2:])):
        task_ids = {f"{channel}-{index}" for index in range(len(rows))}
        receipts = [_receipt(snapshot, source, row, f"{channel}-{index}", channel) for index, row in enumerate(rows)]
        with patch.object(store, "verify", wraps=store.verify) as verify:
            adopt_fragments(snapshot, receipts, task_ids, channel, source_normalization=True)
            assert [call.args[0] for call in verify.call_args_list] == [source.ref, source.ref]

    result = snapshot.commit({"level": "L1"})
    assert store.read_rows(result) == source.rows[:2]
    assert store.read_rows(result, "errors") == source.rows[2:]
    assert len(store.read_rows(result, "lineage")) == len(source.rows)


def test_parent_tampering_between_adoptions_is_rejected(store_run: tuple[ArtifactStore, str]) -> None:
    store, run_id = store_run
    source = _raw_source(store, run_id, "source", ("first", None))
    snapshot = _normalization_attempt(store, run_id, [source])
    data_receipt = _receipt(snapshot, source, source.rows[0], "data")
    error_receipt = _receipt(snapshot, source, source.rows[1], "errors", "errors")
    adopt_fragments(snapshot, [data_receipt], {"data"}, source_normalization=True)
    source.payload.write_bytes(source.payload.read_bytes() + b"tampered")

    with pytest.raises(ContractError, match="Artifact payload mismatch"):
        adopt_fragments(snapshot, [error_receipt], {"errors"}, "errors", source_normalization=True)

    assert not (snapshot.work / "fragment_plan-errors.json").exists()
    assert not (snapshot.work / "errors").exists()
    assert snapshot.counts == {"data": 1, "lineage": 1}


def test_later_fragment_payload_tampering_is_rejected(store_run: tuple[ArtifactStore, str]) -> None:
    store, run_id = store_run
    source = _raw_source(store, run_id, "source", ("first", "second"))
    snapshot = _normalization_attempt(store, run_id, [source])
    receipts = [_receipt(snapshot, source, row, str(index)) for index, row in enumerate(source.rows)]
    receipt = json.loads(receipts[1].read_text())
    payload = receipts[1].parent / receipt["payload"]
    payload.write_bytes(payload.read_bytes() + b"tampered")

    with pytest.raises(ContractError, match="Fragment payload does not match its receipt"):
        adopt_fragments(snapshot, receipts, {"0", "1"}, source_normalization=True)

    _assert_unpublished(snapshot)


@pytest.mark.parametrize(
    "invalid_field",
    ["trace_record_id", "trace_source_id", "trace_source_snapshot_id", "file", "row_index", "byte_offset"],
)
def test_later_source_record_still_requires_valid_identity_and_locator(
    store_run: tuple[ArtifactStore, str], invalid_field: str
) -> None:
    store, run_id = store_run
    source = _raw_source(store, run_id, "source", ("first", "second"))
    snapshot = _normalization_attempt(store, run_id, [source])
    invalid = dict(source.rows[1])
    if invalid_field.startswith("trace_"):
        invalid[invalid_field] = "incorrect"
    else:
        locator = json.loads(invalid["trace_source_locator"])
        invalid_values = {"file": "wrong.parquet", "row_index": -1, "byte_offset": source.payload.stat().st_size}
        locator[invalid_field] = invalid_values[invalid_field]
        invalid["trace_source_locator"] = json.dumps(locator, sort_keys=True)
        invalid["trace_record_id"] = digest({"snapshot": invalid["trace_source_snapshot_id"], "locator": locator})
    receipts = [
        _receipt(snapshot, source, source.rows[0], "first"),
        _receipt(snapshot, source, invalid, "second"),
    ]

    with pytest.raises(ContractError, match=r"Source record identity or raw locator|Source byte locator"):
        adopt_fragments(snapshot, receipts, {"first", "second"}, source_normalization=True)

    _assert_unpublished(snapshot)


def test_later_receipt_still_requires_matching_attempt_identity(store_run: tuple[ArtifactStore, str]) -> None:
    store, run_id = store_run
    source = _raw_source(store, run_id, "source", ("first", "second"))
    snapshot = _normalization_attempt(store, run_id, [source])
    receipts = [_receipt(snapshot, source, row, str(index)) for index, row in enumerate(source.rows)]
    receipt = json.loads(receipts[1].read_text())
    receipt["attempt_id"] = "another-attempt"
    receipts[1].write_text(json.dumps(receipt))

    with pytest.raises(ContractError, match="Fragment identity, input or output channel mismatch"):
        adopt_fragments(snapshot, receipts, {"0", "1"}, source_normalization=True)

    _assert_unpublished(snapshot)


def test_parent_tampering_during_reused_validation_is_rejected(store_run: tuple[ArtifactStore, str]) -> None:
    store, run_id = store_run
    source = _raw_source(store, run_id, "source", ("first", "second"))
    snapshot = _normalization_attempt(store, run_id, [source])
    receipts = [_receipt(snapshot, source, row, str(index)) for index, row in enumerate(source.rows)]
    validate = fragments._validate_source_records
    validated = 0

    def validate_then_tamper(*args, **kwargs) -> None:
        nonlocal validated
        validate(*args, **kwargs)
        validated += 1
        if validated == len(receipts):
            source.payload.write_bytes(source.payload.read_bytes() + b"tampered")

    with (
        patch.object(fragments, "_validate_source_records", side_effect=validate_then_tamper),
        pytest.raises(ContractError, match="Artifact payload mismatch"),
    ):
        adopt_fragments(snapshot, receipts, {"0", "1"}, source_normalization=True)

    _assert_unpublished(snapshot)
