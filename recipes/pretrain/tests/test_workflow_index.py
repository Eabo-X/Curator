# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: S101, PLR2004
"""Read the lightweight NeMo index writer's output and reject inconsistent index pairs."""

from __future__ import annotations

import runpy
import struct
from typing import TYPE_CHECKING

import numpy as np
import pytest

from curator_pretrain import workflow_index
from curator_pretrain.config import REPOSITORY
from curator_pretrain.contracts import ContractError
from curator_pretrain.workflow_index import read_domain_index

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("dtype", [np.uint16, np.int32])
def test_reads_curator_writer_output(tmp_path: Path, dtype: type, monkeypatch: pytest.MonkeyPatch) -> None:
    # Load the standalone NumPy writer without importing the Linux-only nemo_curator package initializer.
    utility = runpy.run_path(str(REPOSITORY / "nemo_curator/utils/merge_file_prefixes.py"))
    prefix = tmp_path / "domain.v1"
    idx_path = str(prefix) + ".idx"
    builder = utility["IndexedDatasetBuilder"](str(prefix) + ".bin", dtype)
    builder.data_file.write(np.arange(6, dtype=dtype).tobytes())
    builder.sequence_lengths.extend([2, 0, 3, 1])
    builder.document_indices.extend([2, 4])
    builder.finalize(idx_path)
    monkeypatch.setattr(workflow_index, "_CHUNK_SIZE", 2)
    index = read_domain_index(prefix, 6)
    lengths, boundaries, written_dtype = utility["extract_index_contents"](idx_path)
    np.testing.assert_array_equal(index.sequence_lengths, lengths)
    np.testing.assert_array_equal(index.document_indices, boundaries)
    assert index.token_count == 6
    assert index.token_dtype == written_dtype
    assert not index.sequence_lengths.flags.writeable


def _index() -> bytes:
    header = struct.pack("<9sQBQQ", b"MMIDIDX\x00\x00", 1, 8, 3, 4)
    return header + struct.pack("<3i3q4q", 1, 2, 1, 0, 2, 6, 0, 1, 2, 3)


@pytest.mark.parametrize(
    ("offset", "replacement", "match"),
    [
        (0, b"X", "MMIDIDX"),
        (9, struct.pack("<Q", 2), "version"),
        (17, b"\xff", "dtype code"),
        (18, struct.pack("<Q", 1 << 60), "byte size"),
        (26, struct.pack("<Q", 0), "document boundaries"),
        (34, struct.pack("<i", -1), "Negative sequence length"),
        (34, struct.pack("<i", 1_000), "exceed"),
        (42, struct.pack("<i", 0), "all tokens"),
        (46, struct.pack("<q", 2), "byte pointers"),
        (62, struct.pack("<q", 7), "byte pointers"),
        (70, struct.pack("<q", -1), "start at zero"),
        (86, struct.pack("<q", 0), "nondecreasing"),
        (94, struct.pack("<q", 2), "end at sequence count"),
    ],
)
def test_rejects_invalid_fields(
    tmp_path: Path, offset: int, replacement: bytes, match: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    contents = bytearray(_index())
    contents[offset : offset + len(replacement)] = replacement
    (tmp_path / "d.idx").write_bytes(contents)
    (tmp_path / "d.bin").write_bytes(bytes(8))
    monkeypatch.setattr(workflow_index, "_CHUNK_SIZE", 2)
    with pytest.raises(ContractError, match=match):
        read_domain_index(tmp_path / "d", 4)


@pytest.mark.parametrize(
    ("contents", "bin_bytes", "expected", "match"),
    [
        (b"x", 8, 4, "Truncated"),
        (_index()[:-1], 8, 4, "byte size"),
        (_index() + b"x", 8, 4, "byte size"),
        (_index(), 7, 4, "token count and dtype"),
        (_index(), 8, 3, "token count and dtype"),
    ],
)
def test_checks_inventory_and_file_extents(
    tmp_path: Path, contents: bytes, bin_bytes: int, expected: int, match: str
) -> None:
    (tmp_path / "d.idx").write_bytes(contents)
    (tmp_path / "d.bin").write_bytes(bytes(bin_bytes))
    with pytest.raises(ContractError, match=match):
        read_domain_index(tmp_path / "d", expected)
