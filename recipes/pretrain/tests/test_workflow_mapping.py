# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: S101
"""Document provenance across pruning, tokenizer reordering and real MMIDIDX boundaries."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from curator_pretrain import workflow_mapping
from curator_pretrain.artifacts import ArtifactStore
from curator_pretrain.config import RECIPE_DIR, REPOSITORY
from curator_pretrain.contracts import ArtifactRef, ContractError
from curator_pretrain.workflow_mapping import publish_domain_map, publish_index_map

if TYPE_CHECKING:
    from pathlib import Path

PoolFixture = tuple[ArtifactStore, str, ArtifactRef]


@pytest.fixture
def pool(tmp_path: Path) -> PoolFixture:
    store = ArtifactStore(tmp_path / "store")
    run = store.create_run({}, REPOSITORY, RECIPE_DIR)
    documents = []
    for name in ("web", "code"):
        snapshot = store.start_attempt(store.new_application(run, name, {}))
        snapshot.write_rows(
            "data",
            [
                {
                    "trace_record_id": f"{name}{i}",
                    "trace_source_id": name,
                    "trace_source_snapshot_id": f"snap-{name}",
                    "trace_content_hash": f"h{i}",
                    "text": "shared text",
                    "level": "L2",
                }
                for i in range(2)
            ],
        )
        documents.append(snapshot.commit({"source_revision": f"{name}-rev"}).to_dict())
    snapshot = store.start_attempt(store.new_application(run, "pool", {}, tuple(ArtifactRef(**r) for r in documents)))
    (snapshot.work / "raw").mkdir()
    (snapshot.work / "raw" / "pool.json").write_text("{}")
    return store, run, snapshot.commit({"documents": documents})


def _assign(pool: PoolFixture, ids: list[str], names: list[str], pruned: int = 0) -> ArtifactRef:
    store, run, ref = pool
    snapshot = store.start_attempt(store.new_application(run, "domains", {}, (ref,)))
    folder = snapshot.work / "raw" / "assignments"
    folder.mkdir(parents=True)
    pq.write_table(pa.table({"trace_record_id": ids, "domain_id": names}), folder / "source.parquet")
    metadata = {"pool_artifact_id": ref.artifact_id, "pruned_documents": pruned}
    publish_domain_map(metadata, snapshot, ref)
    return snapshot.commit(metadata)


def _index(
    pool: PoolFixture, mapping: ArtifactRef, ordered: list[str], lengths: list[int], bounds: list[int]
) -> ArtifactRef:
    store, run, ref = pool
    snapshot = store.start_attempt(store.new_application(run, "tokenize", {}, (ref, mapping)))
    raw = snapshot.work / "raw"
    raw.mkdir()
    prefix = raw / "d.bin"
    prefix.write_bytes(bytes(sum(lengths) * 2))
    offsets = [sum(lengths[:i]) * 2 for i in range(len(lengths))]
    (raw / "d.idx").write_bytes(
        struct.pack("<9sQBQQ", b"MMIDIDX\x00\x00", 1, 8, len(lengths), len(bounds))
        + struct.pack(f"<{len(lengths)}i", *lengths)
        + struct.pack(f"<{len(lengths)}q", *offsets)
        + struct.pack(f"<{len(bounds)}q", *bounds)
    )
    pq.write_table(pa.table({"trace_record_id": ordered}), raw / "d.documents.parquet")
    metadata = {
        "pool_artifact_id": ref.artifact_id,
        "domain_mapping_artifact_id": mapping.artifact_id,
        "domains": [{"prefix": "raw/d", "domain_id": "d", "token_count": sum(lengths)}],
    }
    publish_index_map(metadata, snapshot, mapping)
    return snapshot.commit(metadata)


def test_keeps_location_for_reordered_multisequence_and_empty_documents(
    pool: PoolFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(workflow_mapping, "_BATCH_SIZE", 2)
    store, _, _ = pool
    mapping = _assign(pool, ["web1", "code1", "web0"], ["d"] * 3, pruned=1)
    indexed = _index(pool, mapping, ["code1", "web0", "web1"], [2, 1, 4], [0, 2, 2, 3])
    metadata = store.verify(indexed)["metadata"]
    rows = pq.read_table(store.root / indexed.relative_path / metadata["document_map"]).to_pylist()
    assert [(r["trace_record_id"], r["token_start"], r["token_count"]) for r in rows] == [
        ("code1", 0, 3),
        ("web0", 3, 0),
        ("web1", 3, 4),
    ]
    assert [r["document_index"] for r in rows] == [0, 1, 2]
    assert rows[0]["trace_source_id"] == "code"
    assert rows[0]["trace_source_revision"] == "code-rev"
    assert store.verify(mapping)["metadata"]["pruned_documents"] == 1


@pytest.mark.parametrize(
    ("ids", "count", "error"),
    [
        (["web0", "external"], 2, "Unknown"),
        (["web0", "code0", "web0"], 1, "repeated"),
        (["web0", "web0"], 2, "duplicate"),
        (["web0", "web1", "code1"], 0, "omits 1"),
    ],
)
def test_foreign_duplicate_and_undeclared_drops_fail(
    pool: PoolFixture, monkeypatch: pytest.MonkeyPatch, ids: list[str], count: int, error: str
) -> None:
    monkeypatch.setattr(workflow_mapping, "_BATCH_SIZE", 2)
    with pytest.raises(ContractError, match=error):
        _assign(pool, ids, ["d"] * len(ids), pruned=count)


@pytest.mark.parametrize(
    ("names", "ordered", "error"),
    [
        (["e", "d"], ["web1", "web0"], "wrong-domain"),
        (["d", "d"], ["web0"], "entire Megatron"),
        (["d", "d"], ["web0", "web1", "code0"], "exceed"),
        (["d", "d"], ["web0", "web0"], "duplicate"),
    ],
)
def test_tokenizer_sidecar_must_match_assignment_and_index(
    pool: PoolFixture, names: list[str], ordered: list[str], error: str
) -> None:
    mapping = _assign(pool, ["web0", "web1"], names, pruned=2)
    with pytest.raises(ContractError, match=error):
        _index(pool, mapping, ordered, [3, 4], [0, 1, 2])


def test_missing_declared_inventory_cannot_be_published(pool: PoolFixture) -> None:
    store, run, ref = pool
    mapping = _assign(pool, ["web0"], ["d"], pruned=3)
    snapshot = store.start_attempt(store.new_application(run, "tokenize", {}, (ref, mapping)))
    raw = snapshot.work / "raw"
    raw.mkdir()
    for name in ("d.bin", "d.idx"):
        (raw / name).touch()
    metadata = {
        "pool_artifact_id": ref.artifact_id,
        "domain_mapping_artifact_id": mapping.artifact_id,
        "domains": [{"prefix": "raw/d", "domain_id": "d"}],
    }
    with pytest.raises(ContractError, match="declare its positive token count"):
        publish_index_map(metadata, snapshot, mapping)


def test_domains_must_declare_the_exact_pool_input(pool: PoolFixture) -> None:
    store, run, ref = pool
    snapshot = store.start_attempt(store.new_application(run, "domains", {}, (ref,)))
    altered = ArtifactRef(ref.artifact_id, ref.relative_path, "0" * 64)
    with pytest.raises(ContractError, match="exact frozen Pool"):
        publish_domain_map({"pool_artifact_id": ref.artifact_id}, snapshot, altered)


@pytest.mark.parametrize("missing", ["domains", "pool"])
def test_index_requires_both_immutable_parents(pool: PoolFixture, missing: str) -> None:
    store, run, ref = pool
    mapping = _assign(pool, ["web0"], ["d"], pruned=3)
    inputs = (ref,) if missing == "domains" else (mapping,)
    snapshot = store.start_attempt(store.new_application(run, "tokenize", {}, inputs))
    metadata = {"pool_artifact_id": ref.artifact_id, "domain_mapping_artifact_id": mapping.artifact_id}
    with pytest.raises(ContractError, match="exact domain assignment"):
        publish_index_map(metadata, snapshot, mapping)
