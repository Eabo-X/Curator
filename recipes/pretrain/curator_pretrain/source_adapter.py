# SPDX-License-Identifier: Apache-2.0
"""Source-specific provenance adaptation shared with CPU golden comparisons."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq

from .contracts import (
    L3_ATTRIBUTE_COLUMNS,
    LEVEL_SCHEMA_VERSION,
    PROTECTED_COLUMNS,
    ContractError,
    digest,
    file_sha256,
)
from .dedup import content_id
from .raw_formats import require_normalization_reader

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
        kind = require_normalization_reader(path)
        if kind == "parquet":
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
            yield from read_jsonl_records(path, item)


def read_jsonl_records(path: Path, item: dict[str, Any]) -> Iterator[tuple[dict[str, Any], Any, str | None]]:
    """Keep physical line positions and rejected bytes for the NeMo provenance reader."""
    if require_normalization_reader(path) != "jsonl":
        msg = "The line adapter requires an uncompressed JSONL/NDJSON original"
        raise ContractError(msg)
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


def normalize_records(  # noqa: PLR0913
    records: Iterator[tuple[dict[str, Any], Any, str | None]],
    source: dict[str, Any],
    provenance: dict[str, Any],
    maximum_records: int,
    *,
    policy: dict[str, Any] | None = None,
    profile: dict[str, Any] | None = None,
    apply_text_policy: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    policy = policy or {"bare": False, "drop_fields": [], "max_whitespace_run_chars": 128}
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
        if error or not isinstance(payload, dict):
            errors.append({**base, "reason_code": error or "invalid_record", "normalization_outcome": "error"})
            continue
        if text is None:
            errors.append({**base, "reason_code": "empty_text", "normalization_outcome": "reject"})
            continue
        text = text.decode("utf-8", errors="replace") if isinstance(text, bytes) else str(text)
        if not text.strip():
            errors.append({**base, "reason_code": "empty_text", "normalization_outcome": "reject"})
            continue
        if apply_text_policy:
            text = limit_whitespace(text, policy["max_whitespace_run_chars"])
        original_value = payload.get(source.get("id_field", "id"))
        original_id = original_value
        original_id = str(original_id) if original_id is not None else None
        try:
            hashed_text = content_id(text)
            if original_id is not None:
                original_id.encode("utf-8")
        except UnicodeEncodeError:
            errors.append({**base, "reason_code": "invalid_unicode_fields", "normalization_outcome": "error"})
            continue
        replaced = (
            PROTECTED_COLUMNS
            | L3_ATTRIBUTE_COLUMNS
            | {source.get("id_field", "id"), source.get("text_field", "text"), "source_id", "input_ids", "token_count"}
        )
        auxiliary = (
            {}
            if policy["bare"]
            else {
                key: value
                for key, value in payload.items()
                if key not in replaced and not key.startswith("trace_") and key not in policy["drop_fields"]
            }
        )
        rows.append(
            {
                **auxiliary,
                **base,
                "id": hashed_text,
                "source_id": original_value,
                "trace_source_record_id": original_id,
                "trace_source_revision": provenance.get("revision", source.get("revision")),
                "text": text,
                "trace_content_hash": hashed_text,
                "language": source.get("language"),
                "data_types": source.get("data_types", ["other"]),
                "trace_processing_profile": profile["name"] if profile else "marin_default",
                "trace_processing_profile_sha256": profile["policy_sha256"] if profile else None,
                "trace_keep_fuzzy_duplicates": profile["policy"]["dedup"]["keep_fuzzy_duplicates"]
                if profile
                else False,
            }
        )
    return rows, errors


def limit_whitespace(text: str, cap: int) -> str:
    return re.sub(r"\s{" + str(cap + 1) + r",}", lambda match: match.group(0)[:cap], text)


def require_normalized_output(input_records: int, output_records: int, text_field: str) -> None:
    if input_records > 0 and output_records == 0:
        msg = (
            f"All {input_records} records were filtered during normalize; check missing/empty text and text_field={text_field!r}. "
            "Marin rejects this nonempty-but-all-filtered source; its L0 and failed-attempt evidence remain available."
        )
        raise ContractError(msg)


def require_normalization_partition(total_bytes: int, target_partition_bytes: int) -> None:
    partitions = max(1, total_bytes // target_partition_bytes)
    if partitions > 1:
        msg = (
            f"Marin plans {partitions} normalized partitions at target_partition_bytes={target_partition_bytes}; "
            "this bounded adapter supports its single-partition path only. Distributed Marin-equivalent repartitioning is pending."
        )
        raise ContractError(msg)


def nonempty_text(text: str) -> bool:
    return bool(text.strip())


def cleaned_level(level: str) -> str:
    if level != "L1":
        msg = "Cleaning consumes normalized L1; rewriting higher-level data requires reprocessing its gates"
        raise ContractError(msg)
    return "L1"
