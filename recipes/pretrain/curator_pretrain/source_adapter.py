# SPDX-License-Identifier: Apache-2.0
"""Source-specific provenance adaptation shared with CPU golden comparisons."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq

from .contracts import LEVEL_SCHEMA_VERSION, ContractError, digest, file_sha256
from .dedup import content_id

if TYPE_CHECKING:
    from collections.abc import Iterator


def source_inventory(source: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "file_order": index,
            "name": Path(name).name,
            "bytes": Path(name).stat().st_size,
            "sha256": file_sha256(Path(name)),
        }
        for index, name in enumerate(sorted(source["files"]))
    ]


def read_raw_records(folder: Path, files: list[dict[str, Any]]) -> Iterator[tuple[dict[str, Any], Any, str | None]]:
    for item in files:
        path = folder / "raw" / f"{item['file_order']:06d}-{item['name']}"
        if path.suffix == ".parquet":
            parquet = pq.ParquetFile(path)
            for group in range(parquet.num_row_groups):
                row_index = 0
                for batch in parquet.iter_batches(batch_size=1024, row_groups=[group]):
                    for row in batch.to_pylist():
                        locator = {
                            "file_order": item["file_order"],
                            "file": item["name"],
                            "row_group": group,
                            "row_index": row_index,
                        }
                        yield locator, row, None
                        row_index += 1
        else:
            offset = 0
            with path.open("rb") as stream:
                for row_index, raw in enumerate(stream):
                    locator = {
                        "file_order": item["file_order"],
                        "file": item["name"],
                        "row_index": row_index,
                        "byte_offset": offset,
                    }
                    offset += len(raw)
                    try:
                        row = json.loads(raw)
                    except (ValueError, UnicodeDecodeError):
                        yield locator, {"raw_base64": base64.b64encode(raw).decode("ascii")}, "invalid_json"
                    else:
                        yield locator, row, None


def normalize_records(
    records: Iterator[tuple[dict[str, Any], Any, str | None]],
    source: dict[str, Any],
    provenance: dict[str, Any],
    maximum_records: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows, errors = [], []
    for locator, payload, error in records:
        if len(rows) + len(errors) >= maximum_records:
            msg = "Bounded record limit exceeded; configure a distributed adapter for larger data"
            raise ContractError(msg)
        identity = digest({"snapshot": provenance["source_snapshot_id"], "locator": locator})
        base = {
            "trace_record_id": identity,
            "trace_source_snapshot_id": provenance["source_snapshot_id"],
            "trace_source_id": source["source_id"],
            "trace_source_locator": json.dumps(locator, sort_keys=True),
            "level": "L1",
            "level_schema_version": LEVEL_SCHEMA_VERSION,
            "source_payload_json": json.dumps(payload, ensure_ascii=True, default=str),
        }
        text = payload.get(source.get("text_field", "text")) if isinstance(payload, dict) else None
        if error or not isinstance(text, str):
            errors.append({**base, "reason_code": error or "missing_or_nonstring_text"})
            continue
        original_id = payload.get(source.get("id_field", "id"))
        original_id = str(original_id) if original_id is not None else None
        try:
            hashed_text = content_id(text)
            if original_id is not None:
                original_id.encode("utf-8")
        except UnicodeEncodeError:
            errors.append({**base, "reason_code": "invalid_unicode_fields"})
            continue
        rows.append(
            {
                **base,
                "trace_source_record_id": original_id,
                "trace_source_revision": source.get("revision"),
                "text": text,
                "trace_content_hash": hashed_text,
                "language": source.get("language"),
                "data_types": source.get("data_types", ["other"]),
            }
        )
    return rows, errors


def limit_whitespace(text: str, cap: int) -> str:
    return re.sub(r"\s{" + str(cap + 1) + r",}", lambda match: match.group(0)[:cap], text)


def nonempty_text(text: str) -> bool:
    return bool(text.strip())


def cleaned_level(level: str) -> str:
    if level != "L1":
        msg = "Cleaning consumes normalized L1; rewriting higher-level data requires reprocessing its gates"
        raise ContractError(msg)
    return "L1"
