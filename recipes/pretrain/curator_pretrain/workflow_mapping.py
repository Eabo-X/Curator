# SPDX-License-Identifier: Apache-2.0
"""Bind retained domain assignments and Megatron document positions to a frozen Pool."""

from __future__ import annotations

import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .contracts import ArtifactRef, ContractError
from .workflow_index import read_domain_index

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .artifacts import Snapshot

_DOMAIN_MAP = "raw/domain_documents.parquet"
_INDEX_MAP = "raw/indexed_documents.parquet"
_COLUMNS = [
    "trace_record_id",
    "domain_id",
    "trace_source_id",
    "trace_source_snapshot_id",
    "trace_source_revision",
    "document_artifact_id",
]
_DOMAIN_SCHEMA = pa.schema([(name, pa.string()) for name in _COLUMNS])
_INDEX_SCHEMA = pa.schema(
    [*_DOMAIN_SCHEMA, ("document_index", pa.int64()), ("token_start", pa.int64()), ("token_count", pa.int64())]
)
_BATCH_SIZE = 8192


def _text_batches(path: Path, columns: list[str]) -> Iterator[pa.RecordBatch]:
    if not path.is_file():
        msg = f"Missing document mapping input: {path.name}"
        raise ContractError(msg)
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow
    for name in columns:
        if schema.names.count(name) != 1:
            msg = f"Document mapping requires column {name} in {path.name}"
            raise ContractError(msg)
        dtype = schema.field(name).type
        if pa.types.is_dictionary(dtype):
            dtype = dtype.value_type
        if not (pa.types.is_string(dtype) or pa.types.is_large_string(dtype)):
            msg = f"Document mapping requires string column {name}"
            raise ContractError(msg)
    yield from parquet.iter_batches(columns=columns, batch_size=_BATCH_SIZE)


@contextmanager
def _registry(snapshot: Snapshot) -> Iterator[sqlite3.Connection]:
    # Use an on-disk primary key for global membership and duplicate checks.
    with (
        TemporaryDirectory(prefix="document-registry-", dir=snapshot.work.parent) as scratch,
        closing(sqlite3.connect(Path(scratch) / "documents.sqlite")) as db,
    ):
        db.execute(
            "CREATE TABLE docs (id TEXT PRIMARY KEY NOT NULL CHECK(id <> ''), domain TEXT, "
            "source TEXT NOT NULL CHECK(source <> ''), snapshot TEXT NOT NULL CHECK(snapshot <> ''), "
            "revision TEXT, artifact TEXT NOT NULL) WITHOUT ROWID"
        )
        db.execute(
            "CREATE TEMP TABLE batch (id TEXT UNIQUE NOT NULL CHECK(id <> ''), "
            "domain TEXT NOT NULL CHECK(domain <> ''))"
        )
        try:
            yield db
        except sqlite3.IntegrityError as exc:
            msg = "Document mapping contains a duplicate, empty or null identity"
            raise ContractError(msg) from exc


def _consume(db: sqlite3.Connection, ids: list[str], domains: list[str]) -> pa.Table:
    db.execute("DELETE FROM batch")
    db.executemany("INSERT INTO batch VALUES (?, ?)", zip(ids, domains, strict=True))
    rows = db.execute(
        "SELECT b.id,b.domain,d.source,d.snapshot,d.revision,d.artifact "
        "FROM batch b JOIN docs d ON b.id=d.id WHERE d.domain IS NULL OR d.domain=b.domain "
        "ORDER BY b.rowid"
    ).fetchall()
    if len(rows) != len(ids):
        msg = "Unknown, repeated or wrong-domain trace_record_id in document mapping"
        raise ContractError(msg)
    db.execute("DELETE FROM docs WHERE id IN (SELECT id FROM batch)")
    return pa.Table.from_arrays(
        [pa.array([row[i] for row in rows], type=pa.string()) for i in range(len(_COLUMNS))], schema=_DOMAIN_SCHEMA
    )


def _load_pool_documents(db: sqlite3.Connection, snapshot: Snapshot, pool: ArtifactRef) -> None:
    for item in snapshot.store.verify(pool)["metadata"]["documents"]:
        ref = ArtifactRef(**item)
        meta = snapshot.store.verify(ref)["metadata"]
        for shard in sorted((snapshot.store.root / ref.relative_path / "data").glob("*.parquet")):
            columns = ["trace_record_id", "trace_source_id", "trace_source_snapshot_id"]
            if "trace_source_revision" in pq.read_schema(shard).names:
                columns.append("trace_source_revision")
            for batch in _text_batches(shard, columns):
                data = batch.to_pydict()
                revisions = data.get("trace_source_revision", [meta.get("source_revision")] * batch.num_rows)
                db.executemany(
                    "INSERT INTO docs VALUES (?, NULL, ?, ?, ?, ?)",
                    zip(
                        data["trace_record_id"],
                        data["trace_source_id"],
                        data["trace_source_snapshot_id"],
                        revisions,
                        [ref.artifact_id] * batch.num_rows,
                        strict=True,
                    ),
                )
        snapshot.store.verify(ref)


def publish_domain_map(
    metadata: dict, snapshot: Snapshot, pool: ArtifactRef, *, expected_domains: int | None = None
) -> None:
    """Join adapter-provided retained assignments to the canonical source identities before commit."""
    if pool not in snapshot.application.inputs or metadata.get("pool_artifact_id") != pool.artifact_id:
        msg = "Domain assignments must declare the exact frozen Pool as an input"
        raise ContractError(msg)
    files = sorted((snapshot.work / "raw" / "assignments").glob("*.parquet"))
    if not files:
        msg = "domains must return raw/assignments/*.parquet with trace_record_id and domain_id"
        raise ContractError(msg)
    target = snapshot.work / _DOMAIN_MAP
    observed = set()
    retained_count = 0
    with _registry(snapshot) as db, target.open("xb") as stream, pq.ParquetWriter(stream, _DOMAIN_SCHEMA) as writer:
        _load_pool_documents(db, snapshot, pool)
        for path in files:
            for batch in _text_batches(path, ["trace_record_id", "domain_id"]):
                ids, domains = (column.to_pylist() for column in batch.columns)
                writer.write_table(_consume(db, ids, domains))
                observed.update(domains)
                retained_count += len(ids)
        pruned = db.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
    if not observed:
        msg = "Domain assignment retained no Pool documents"
        raise ContractError(msg)
    if expected_domains is not None and len(observed) != expected_domains:
        msg = f"Domain assignment retained {len(observed)} distinct domains, but the mix requires {expected_domains}"
        raise ContractError(msg)
    declared = metadata.get("pruned_documents", 0)
    if type(declared) is not int or declared != pruned:
        msg = f"Domain mapping omits {pruned} Pool documents; declare that exact pruned_documents count"
        raise ContractError(msg)
    domain_ids = sorted(observed)
    declared_domains = metadata.get("domain_ids", domain_ids)
    if not isinstance(declared_domains, list) or not all(isinstance(x, str) for x in declared_domains):
        msg = "domain_ids must list the retained domain names"
        raise ContractError(msg)
    if sorted(declared_domains) != domain_ids:
        msg = "Declared domain_ids differ from the retained assignments"
        raise ContractError(msg)
    metadata.update(
        domain_ids=declared_domains, document_map=_DOMAIN_MAP, mapped_documents=retained_count, pruned_documents=pruned
    )


def _ordered_domain(snapshot: Snapshot, db: sqlite3.Connection, domain: dict, writer: pq.ParquetWriter) -> int:
    name, relative, inventory = domain.get("domain_id"), domain.get("prefix"), domain.get("token_count")
    if (
        not isinstance(relative, str)
        or not relative.startswith("raw/")
        or Path(relative).as_posix() != relative
        or ".." in Path(relative).parts
    ):
        msg = "Domain prefix must stay inside the indexed artifact raw directory"
        raise ContractError(msg)
    prefix = snapshot.work / relative
    if not all(Path(str(prefix) + ext).is_file() for ext in (".bin", ".idx")):
        msg = "Domain index files must be sealed and nonempty"
        raise ContractError(msg)
    if type(inventory) is not int or inventory <= 0:
        msg = "Each indexed domain must declare its positive token count"
        raise ContractError(msg)
    index = read_domain_index(prefix, inventory)
    document_count = len(index.document_indices) - 1
    position = offset = 0
    for batch in _text_batches(Path(str(prefix) + ".documents.parquet"), ["trace_record_id"]):
        end = position + batch.num_rows
        if end > document_count:
            msg = "Ordered document IDs exceed the .idx document count"
            raise ContractError(msg)
        mapped = _consume(db, batch.column(0).to_pylist(), [name] * batch.num_rows)
        boundaries = index.document_token_offsets(position, end)
        offset = int(boundaries[-1])
        mapped = mapped.append_column("document_index", pa.array(range(position, end), type=pa.int64()))
        mapped = mapped.append_column("token_start", pa.array(boundaries[:-1]))
        writer.write_table(mapped.append_column("token_count", pa.array(np.diff(boundaries))))
        position = end
    if position != document_count or offset != index.token_count:
        msg = "Ordered document IDs do not cover the entire Megatron index"
        raise ContractError(msg)
    return position


def publish_index_map(metadata: dict, snapshot: Snapshot, mapping: ArtifactRef) -> None:
    """Use the tokenizer's actual write order and the index's real lengths, including document boundaries."""
    if mapping not in snapshot.application.inputs:
        msg = "Indexed mapping must declare the exact domain assignment as an input"
        raise ContractError(msg)
    domain_manifest = snapshot.store.verify(mapping)
    pool_id = domain_manifest["metadata"].get("pool_artifact_id")
    shared_pool = any(
        ref.artifact_id == pool_id and ref.to_dict() in domain_manifest["inputs"]
        for ref in snapshot.application.inputs
    )
    if (
        not shared_pool
        or metadata.get("domain_mapping_artifact_id") != mapping.artifact_id
        or metadata.get("pool_artifact_id") != pool_id
    ):
        msg = "Indexed mapping must reference the exact domain assignment and frozen Pool"
        raise ContractError(msg)
    src = snapshot.store.root / mapping.relative_path / _DOMAIN_MAP
    domains = metadata.get("domains")
    if not isinstance(domains, list) or not domains:
        msg = "Expected nonempty indexed domains"
        raise ContractError(msg)
    names, prefixes = set(), set()
    with (
        _registry(snapshot) as db,
        (snapshot.work / _INDEX_MAP).open("xb") as stream,
        pq.ParquetWriter(stream, _INDEX_SCHEMA) as writer,
    ):
        for batch in _text_batches(src, _COLUMNS):
            db.executemany(
                "INSERT INTO docs VALUES (?, ?, ?, ?, ?, ?)",
                zip(*(column.to_pylist() for column in batch.columns), strict=True),
            )
        mapped_count = 0
        for domain in domains:
            if not isinstance(domain, dict) or not isinstance(domain.get("domain_id"), str) or not domain["domain_id"]:
                msg = "Indexed domain requires a domain_id"
                raise ContractError(msg)
            if (
                not isinstance(domain.get("prefix"), str)
                or domain["prefix"] in prefixes
                or domain["domain_id"] in names
            ):
                msg = "Indexed domains require unique prefixes and identities"
                raise ContractError(msg)
            prefixes.add(domain["prefix"])
            names.add(domain["domain_id"])
            mapped_count += _ordered_domain(snapshot, db, domain, writer)
        if db.execute("SELECT 1 FROM docs LIMIT 1").fetchone():
            msg = "Indexed documents do not cover all retained domain assignments"
            raise ContractError(msg)
    metadata.update(document_map=_INDEX_MAP, mapped_documents=mapped_count, index_validation="cpu_verified")
