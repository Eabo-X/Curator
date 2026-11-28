# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: S101
"""Record queries preserve tracing evidence while bounding repeated verification."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import xxhash

from curator_pretrain import queries
from curator_pretrain.artifacts import ArtifactStore
from curator_pretrain.contracts import ContractError, file_sha256
from curator_pretrain.queries import trace_record

if TYPE_CHECKING:
    from typing import Any

    from curator_pretrain.contracts import ArtifactRef


@pytest.fixture
def store_run(tmp_path: Path) -> tuple[ArtifactStore, str]:
    store = ArtifactStore(tmp_path / "store")
    recipe = Path(__file__).resolve().parents[1]
    return store, store.create_run({}, recipe.parents[1], recipe)


def _document(identity: str) -> dict[str, str]:
    text = f"text for {identity}"
    return {
        "trace_record_id": identity,
        "trace_source_snapshot_id": "source-snapshot",
        "trace_source_id": "source",
        "trace_content_hash": xxhash.xxh3_128_hexdigest(text.encode("utf-8")),
        "level": "L1",
        "text": text,
    }


def _artifact(
    store_run: tuple[ArtifactStore, str],
    name: str,
    channels: dict[str, list[list[dict[str, Any]] | pa.Table]],
    inputs: tuple[ArtifactRef, ...] = (),
) -> ArtifactRef:
    store, run_id = store_run
    application = store.new_application(run_id, name, {}, inputs)
    snapshot = store.start_attempt(application)
    if "data" not in channels:
        snapshot.write_rows("data", [])
    for channel, partitions in channels.items():
        for rows in partitions:
            if isinstance(rows, pa.Table):
                payload = store.root.parent / f"{application.artifact_id}-{channel}.parquet"
                pq.write_table(rows, payload)
                snapshot.import_parquet(channel, payload, file_sha256(payload))
            else:
                snapshot.write_rows(channel, rows)
    return snapshot.commit({"label": name})


def _edge(parent: ArtifactRef, input_id: str, output_id: str) -> dict[str, str]:
    return {
        "input_artifact_id": parent.artifact_id,
        "input_record_id": input_id,
        "output_record_id": output_id,
        "relation": "derived_from",
    }


def test_trace_keeps_channel_order_lineage_and_shared_ancestor_semantics(
    store_run: tuple[ArtifactStore, str],
) -> None:
    store, _run_id = store_run
    base = _artifact(store_run, "base", {"data": [[_document("other")], [_document("raw")]]})
    left_record = {**_document("left"), "reason": "filtered"}
    left = _artifact(
        store_run,
        "left",
        {"rejected": [[left_record]], "lineage": [[_edge(base, "raw", "left")]]},
        (base,),
    )
    right_record = {"trace_record_id": "right", "reason_code": "malformed"}
    right = _artifact(
        store_run,
        "right",
        {"errors": [[right_record]], "lineage": [[_edge(base, "raw", "right")]]},
        (base,),
    )
    matched_indices = {1023, 1024}
    attributes = [
        {"trace_record_id": "root" if index in matched_indices else f"other-{index}", "ordinal": index}
        for index in range(1026)
    ]
    edges = [_edge(left, "left", "root"), _edge(right, "right", "root")]
    root = _artifact(
        store_run,
        "root",
        {
            "data": [[_document("root")]],
            "attributes": [
                [{"trace_record_id": "root", "ordinal": 0}],
                attributes,
                [{"trace_record_id": "root", "ordinal": 2048}],
            ],
            "decisions": [[{"trace_record_id": "root", "decision": "keep"}]],
            "lineage": [edges],
        },
        (left, right),
    )

    with patch.object(store, "verify", wraps=store.verify) as verify:
        result = trace_record(store, root.artifact_id, "root")
        assert Counter(call.args[0].artifact_id for call in verify.call_args_list) == {
            root.artifact_id: 3,
            left.artifact_id: 2,
            right.artifact_id: 2,
            base.artifact_id: 2,
        }

    assert result["operation"] == {"name": "root", "effective_parameters": {}}
    assert result["metadata"] == {"label": "root"}
    assert result["records"] == {
        "data": [_document("root")],
        "rejected": [],
        "errors": [],
        "attributes": [{"trace_record_id": "root", "ordinal": index} for index in (0, 1023, 1024, 2048)],
        "decisions": [{"trace_record_id": "root", "decision": "keep"}],
    }
    assert result["relations"] == edges
    left_trace, right_trace = result["parents"]
    assert left_trace["records"]["rejected"] == [left_record]
    assert left_trace["parents"][0]["records"]["data"] == [_document("raw")]
    assert right_trace["records"]["errors"] == [right_record]
    assert right_trace["parents"] == [{"artifact_id": base.artifact_id, "record_id": "raw", "already_visited": True}]


def test_trace_ignores_missing_null_and_nonstring_ids_in_auxiliary_channels(
    store_run: tuple[ArtifactStore, str],
) -> None:
    store, _run_id = store_run
    root = _artifact(
        store_run,
        "root",
        {
            "data": [[_document("5")]],
            "attributes": [
                [{"note": "missing identity"}],
                [{"trace_record_id": None, "score": 0}],
                pa.table({"trace_record_id": [5], "score": [1]}),
                pa.table({"trace_record_id": [b"5"], "score": [2]}),
                [],
                [{"trace_record_id": "5", "score": 3}],
            ],
            "lineage": [[{"note": "no output identity", "input_artifact_id": "undeclared"}], []],
        },
    )

    result = trace_record(store, root.artifact_id, "5")

    assert result["records"]["attributes"] == [{"trace_record_id": "5", "score": 3}]
    assert result["relations"] == []
    assert result["parents"] == []
    absent = trace_record(store, root.artifact_id, "absent")
    assert all(rows == [] for rows in absent["records"].values())
    assert absent["relations"] == []


def test_trace_empty_artifact_returns_empty_evidence(store_run: tuple[ArtifactStore, str]) -> None:
    store, _run_id = store_run
    root = _artifact(store_run, "empty", {"data": [[]], "lineage": [[]]})

    result = trace_record(store, root.artifact_id, "absent")

    assert all(rows == [] for rows in result["records"].values())
    assert result["relations"] == []
    assert result["parents"] == []


def test_trace_rejects_lineage_to_an_undeclared_parent(store_run: tuple[ArtifactStore, str]) -> None:
    store, _run_id = store_run
    parent = _artifact(store_run, "parent", {"data": [[_document("parent")]]})
    root = _artifact(
        store_run,
        "root",
        {"data": [[_document("root")]], "lineage": [[_edge(parent, "parent", "root")]]},
    )

    with pytest.raises(ContractError, match="Lineage refers to an undeclared input artifact"):
        trace_record(store, root.artifact_id, "root")


def test_trace_revalidates_artifacts_between_queries(store_run: tuple[ArtifactStore, str]) -> None:
    store, _run_id = store_run
    root = _artifact(store_run, "root", {"data": [[_document("root")]]})
    assert trace_record(store, root.artifact_id, "root")["records"]["data"] == [_document("root")]
    payload = next((store.root / root.relative_path / "data").glob("*.parquet"))
    payload.write_bytes(payload.read_bytes() + b"tampered")

    with pytest.raises(ContractError, match="Artifact payload mismatch"):
        trace_record(store, root.artifact_id, "root")


def test_trace_detects_unmatched_payload_tampering_during_read(store_run: tuple[ArtifactStore, str]) -> None:
    store, _run_id = store_run
    root = _artifact(
        store_run,
        "root",
        {"data": [[_document("root")]], "attributes": [[{"trace_record_id": "other", "score": 1}]]},
    )
    payload = next((store.root / root.relative_path / "attributes").glob("*.parquet"))
    matching_rows = queries._matching_rows

    def read_then_tamper(*args, **kwargs) -> list[dict[str, Any]]:
        rows = matching_rows(*args, **kwargs)
        if args[2] == "lineage":
            payload.write_bytes(payload.read_bytes() + b"tampered")
        return rows

    with (
        patch.object(queries, "_matching_rows", side_effect=read_then_tamper),
        pytest.raises(ContractError, match="Artifact payload mismatch"),
    ):
        trace_record(store, root.artifact_id, "root")
