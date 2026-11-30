# SPDX-License-Identifier: Apache-2.0
"""Separate byte-preserving L0 storage from the available normalization readers."""

from __future__ import annotations

from pathlib import Path

from .contracts import ContractError

NORMALIZATION_FORMATS = frozenset({"parquet", "jsonl"})


def raw_format(filename: str | Path) -> str:
    """Identify reader families without opening, decoding or rewriting an original."""
    name = Path(filename).name.lower()
    if name.endswith(".parquet"):
        return "parquet"
    if name.endswith((".jsonl", ".ndjson")):
        return "jsonl"
    if name.endswith((".warc", ".warc.gz")):
        return "warc"
    if name.endswith((".gz", ".bz2", ".xz", ".zst", ".zstd", ".zip", ".tar", ".tgz", ".7z")):
        return "archive"
    return "other"


def require_normalization_reader(filename: str | Path) -> str:
    kind = raw_format(filename)
    if kind not in NORMALIZATION_FORMATS:
        msg = (
            f"No normalization reader is wired for {filename!s} ({kind}). "
            "Preserve the native file as L0 with --until ingest; normalization needs a "
            "provenance-preserving NeMo extraction/reader adapter. Do not rename or wrap it as Parquet."
        )
        raise ContractError(msg)
    return kind
