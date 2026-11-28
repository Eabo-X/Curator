# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: S101
"""Regression coverage for coordinator-owned Parquet shard allocation."""

from __future__ import annotations

import shutil
from collections import Counter
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pyarrow.parquet as pq
import pytest
import xxhash

from curator_pretrain.artifacts import ArtifactStore, table_from_rows
from curator_pretrain.contracts import ContractError, file_sha256

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any, BinaryIO

    from curator_pretrain.artifacts import Snapshot


@pytest.fixture
def snapshot(tmp_path: Path) -> Snapshot:
    store = ArtifactStore(tmp_path / "store")
    recipe = Path(__file__).resolve().parents[1]
    run_id = store.create_run({}, recipe.parents[1], recipe)
    return store.start_attempt(store.new_application(run_id, "test_shard_allocation", {}))


def _row(index: int) -> dict[str, str]:
    text = f"document {index}"
    return {
        "trace_record_id": f"record-{index}",
        "trace_source_snapshot_id": "source-snapshot",
        "trace_source_id": "source",
        "trace_content_hash": xxhash.xxh3_128_hexdigest(text.encode()),
        "level": "L1",
        "text": text,
    }


def _source(path: Path, rows: list[dict[str, Any]]) -> tuple[Path, str]:
    pq.write_table(table_from_rows(rows), path, compression="zstd")
    return path, file_sha256(path)


def _count_partition_scans(snapshot: Snapshot, monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    original = Path.glob
    counts: Counter[str] = Counter()

    def counted_glob(path: Path, pattern: str) -> Iterator[Path]:
        if path.parent == snapshot.work and pattern == "*.parquet":
            counts[path.name] += 1
        return original(path, pattern)

    monkeypatch.setattr(Path, "glob", counted_glob)
    return counts


def test_mixed_writes_and_imports_scan_each_channel_once(
    snapshot: Snapshot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imported_data = _source(tmp_path / "data.parquet", [_row(1)])
    error_rows = [{"trace_record_id": "bad-0", "reason_code": "invalid_text"}]
    imported_errors = _source(tmp_path / "errors.parquet", error_rows)
    scans = _count_partition_scans(snapshot, monkeypatch)

    snapshot.write_rows("data", [_row(0)])
    snapshot.import_parquet("data", *imported_data)
    snapshot.write_rows("errors", error_rows)
    snapshot.write_rows("data", [_row(2)])
    snapshot.import_parquet("errors", *imported_errors)
    snapshot.write_rows("data", [])

    assert scans == {"data": 1, "errors": 1}
    assert sorted(path.name for path in (snapshot.work / "data").iterdir()) == [
        "part-000000.parquet",
        "part-000001.parquet",
        "part-000002.parquet",
        "part-000003.parquet",
    ]
    assert sorted(path.name for path in (snapshot.work / "errors").iterdir()) == [
        "part-000000.parquet",
        "part-000001.parquet",
    ]
    assert file_sha256(snapshot.work / "data" / "part-000001.parquet") == imported_data[1]
    assert snapshot.counts == {"data": 3, "errors": 2}
    result = snapshot.commit({"level": "L1"})
    assert snapshot.store.read_rows(result) == [_row(0), _row(1), _row(2)]
    assert snapshot.store.read_rows(result, "errors") == error_rows * 2


@pytest.mark.parametrize("entrypoint", ["write", "import"])
def test_existing_shards_determine_initial_number(
    snapshot: Snapshot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entrypoint: str
) -> None:
    folder = snapshot.work / "data"
    folder.mkdir()
    existing, expected_sha = _source(folder / "part-000000.parquet", [])
    imported = _source(tmp_path / "input.parquet", [_row(0)])
    scans = _count_partition_scans(snapshot, monkeypatch)

    if entrypoint == "write":
        snapshot.write_rows("data", [_row(0)])
    else:
        snapshot.import_parquet("data", *imported)
    snapshot.write_rows("data", [_row(1)])

    assert scans == {"data": 1}
    assert file_sha256(existing) == expected_sha
    assert sorted(path.name for path in folder.iterdir()) == [
        "part-000000.parquet",
        "part-000001.parquet",
        "part-000002.parquet",
    ]
    result = snapshot.commit({"level": "L1"})
    assert snapshot.store.read_rows(result) == [_row(0), _row(1)]


@pytest.mark.parametrize("entrypoint", ["write", "import"])
def test_existing_target_is_not_overwritten_and_invalidates_cached_number(
    snapshot: Snapshot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entrypoint: str
) -> None:
    imported = _source(tmp_path / "input.parquet", [_row(1)])
    scans = _count_partition_scans(snapshot, monkeypatch)
    snapshot.write_rows("data", [_row(0)])
    existing, expected_sha = _source(snapshot.work / "data" / "part-000001.parquet", [])
    operation = (
        partial(snapshot.write_rows, "data", [_row(1)])
        if entrypoint == "write"
        else partial(snapshot.import_parquet, "data", *imported)
    )

    with pytest.raises(FileExistsError):
        operation()

    assert file_sha256(existing) == expected_sha
    assert snapshot.counts == {"data": 1}
    snapshot.import_parquet("data", *imported)
    assert scans == {"data": 2}
    assert (snapshot.work / "data" / "part-000002.parquet").is_file()
    result = snapshot.commit({"level": "L1"})
    assert snapshot.store.read_rows(result) == [_row(0), _row(1)]


@pytest.mark.parametrize("entrypoint", ["write", "import"])
def test_failed_output_is_removed_and_retry_rescans_number(
    snapshot: Snapshot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entrypoint: str
) -> None:
    imported = _source(tmp_path / "input.parquet", [_row(1)])
    scans = _count_partition_scans(snapshot, monkeypatch)
    snapshot.write_rows("data", [_row(0)])
    operation = (
        partial(snapshot.write_rows, "data", [_row(1)])
        if entrypoint == "write"
        else partial(snapshot.import_parquet, "data", *imported)
    )

    def fail_after_write(_input: object, writer: BinaryIO, **_kwargs: object) -> None:
        writer.write(b"partial output")
        msg = "injected write failure"
        raise OSError(msg)

    with monkeypatch.context() as failure:
        if entrypoint == "write":
            failure.setattr(pq, "write_table", fail_after_write)
        else:
            failure.setattr(shutil, "copyfileobj", fail_after_write)
        with pytest.raises(OSError, match="injected write failure"):
            operation()

    assert not (snapshot.work / "data" / "part-000001.parquet").exists()
    assert snapshot.counts == {"data": 1}
    snapshot.import_parquet("data", *imported)
    assert scans == {"data": 2}
    assert sorted(path.name for path in (snapshot.work / "data").iterdir()) == [
        "part-000000.parquet",
        "part-000001.parquet",
    ]
    result = snapshot.commit({"level": "L1"})
    assert snapshot.store.read_rows(result) == [_row(0), _row(1)]


def test_import_checksum_failure_does_not_leave_allocated_shard(
    snapshot: Snapshot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imported = _source(tmp_path / "input.parquet", [_row(1)])
    scans = _count_partition_scans(snapshot, monkeypatch)
    snapshot.write_rows("data", [_row(0)])
    copy = shutil.copyfileobj

    def corrupt_copy(reader: BinaryIO, writer: BinaryIO) -> None:
        copy(reader, writer)
        writer.seek(0)
        writer.write(b"corrupted")

    with monkeypatch.context() as failure:
        failure.setattr(shutil, "copyfileobj", corrupt_copy)
        with pytest.raises(ContractError, match="Fragment changed while copying"):
            snapshot.import_parquet("data", *imported)

    assert not (snapshot.work / "data" / "part-000001.parquet").exists()
    assert snapshot.counts == {"data": 1}
    snapshot.write_rows("data", [_row(1)])
    assert scans == {"data": 2}
    result = snapshot.commit({"level": "L1"})
    assert snapshot.store.read_rows(result) == [_row(0), _row(1)]


def test_import_streams_tracing_and_preserves_sealed_fragment(snapshot: Snapshot, tmp_path: Path) -> None:
    total = 2050
    source, expected_sha = _source(tmp_path / "streamed.parquet", [_row(index) for index in range(total)])
    with patch.object(pq.ParquetFile, "read", side_effect=AssertionError("Unbounded tracing read")):
        target = snapshot.import_parquet("data", source, expected_sha)
    assert target == snapshot.work / "data" / "part-000000.parquet"
    assert snapshot.counts == {"data": total}
    assert file_sha256(target) == expected_sha
    result = snapshot.commit({"level": "L1"})
    assert snapshot.store.verify(result)["counts"] == {"data": total}


def test_import_rejects_invalid_tracing_beyond_first_batch(snapshot: Snapshot, tmp_path: Path) -> None:
    rows = [_row(index) for index in range(2050)]
    rows[-1]["trace_source_id"] = ""
    source, expected_sha = _source(tmp_path / "invalid-trace.parquet", rows)
    with pytest.raises(ContractError, match="Protected tracing column"):
        snapshot.import_parquet("data", source, expected_sha)
    assert not snapshot.counts
    assert not (snapshot.work / "data").exists()


def test_import_validates_empty_fragment_schema(snapshot: Snapshot, tmp_path: Path) -> None:
    path = tmp_path / "empty.parquet"
    table = table_from_rows([_row(0)]).drop_columns(["trace_source_id"]).slice(0, 0)
    pq.write_table(table, path)
    with pytest.raises(ContractError, match="protected tracing columns"):
        snapshot.import_parquet("data", path, file_sha256(path))
    assert not snapshot.counts
    assert not (snapshot.work / "data").exists()
