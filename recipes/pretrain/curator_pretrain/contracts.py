# SPDX-License-Identifier: Apache-2.0
"""Persistent project identities, separate from Curator's framework task IDs."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

MARIN_COMMIT = "e19b29901a8da95c5898d38973448ecf61509fa2"
CURATOR_BASE = "5a781387ff6b9b4644da3e42168cee2240bc0a42"
LEVEL_SCHEMA_VERSION = "2.0"
LEVELS = frozenset({"L0", "L1", "L2", "L3", "L4"})
LEVEL_REQUIRED_STATUSES = {
    "L0": {},
    "L1": {"normalization_status": "completed"},
    "L2": {
        "deduplication_status": "completed",
        "decontamination_status": "completed",
        "quality_scoring_status": "not_run",
        "clustering_status": "not_run",
    },
    "L3": {"quality_scoring_status": "completed", "clustering_status": "completed"},
    "L4": {"specialized_validation_status": "passed"},
}
L3_ATTRIBUTE_COLUMNS = frozenset({"quality_score", "quality_bucket", "domain_id", "cluster_id", "embedding"})
DATA_TYPES = frozenset({"web", "code", "math", "synthetic", "long_context", "reasoning", "agentic", "other"})
PROTECTED_COLUMNS = frozenset(
    {
        "trace_record_id",
        "trace_source_snapshot_id",
        "trace_content_hash",
        "trace_source_id",
        "level",
        "level_schema_version",
    }
)


class ContractError(ValueError):
    """An input or output violates a declared project contract."""


class EvalPendingError(ContractError):
    """An operation requires the user's sealed evaluation manifest."""


def canonical_json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )


def digest(value: object) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


def validate_id(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,180}", value):
        msg = f"Unsafe identity: {value!r}"
        raise ContractError(msg)
    return value


@dataclass(frozen=True)
class ArtifactRef:
    artifact_id: str
    relative_path: str
    manifest_sha256: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def assert_level(level: str, data_types: list[str]) -> None:
    if (
        level not in LEVELS
        or not isinstance(data_types, list)
        or not data_types
        or any(not isinstance(value, str) for value in data_types)
        or not set(data_types) <= DATA_TYPES
    ):
        msg = "Expected level L0-L4 and declared data_types"
        raise ContractError(msg)
    if level == "L4" and not set(data_types) & {"synthetic", "long_context", "reasoning", "agentic"}:
        msg = "L4 needs a synthetic/long_context/reasoning/agentic data type"
        raise ContractError(msg)


def level_requirements(level: str) -> dict[str, str]:
    requirements = {}
    for boundary in sorted(LEVELS):
        if boundary > level:
            break
        requirements.update(LEVEL_REQUIRED_STATUSES[boundary])
    return requirements


def _require_artifact_identity(metadata: dict[str, Any], field: str) -> None:
    identity = metadata.get(field)
    if not isinstance(identity, str) or not identity:
        msg = f"Data level requires its frozen {field}"
        raise ContractError(msg)
    validate_id(identity)


def _validate_level_evidence(metadata: dict[str, Any], level: str) -> None:
    evaluation_hash = metadata.get("evaluation_manifest_sha256")
    if level >= "L2" and not (isinstance(evaluation_hash, str) and re.fullmatch(r"[a-f0-9]{64}", evaluation_hash)):
        msg = "L2 and above require the consumed sealed evaluation manifest SHA-256"
        raise ContractError(msg)
    if level >= "L2":
        _require_artifact_identity(metadata, "dedup_reference_pool_artifact_id")
    if level >= "L3":
        for field in ("quality_policy_artifact_id", "domain_mapping_artifact_id"):
            _require_artifact_identity(metadata, field)
    if level == "L4":
        assert_level(level, metadata.get("data_types", []))
        _require_artifact_identity(metadata, "specialized_validation_artifact_id")


def validate_level_metadata(metadata: dict[str, Any]) -> None:
    level = metadata.get("level")
    if (
        metadata.get("level_schema_version") != LEVEL_SCHEMA_VERSION
        or not isinstance(level, str)
        or level not in LEVELS
    ):
        msg = "Data levels require the current L0-L4 schema; preserve legacy artifacts and reprocess explicitly"
        raise ContractError(msg)
    for field, required in level_requirements(level).items():
        if metadata.get(field) != required:
            msg = f"{level} requires {field}={required}; partial scoring/clustering is not a corpus level"
            raise ContractError(msg)
    _validate_level_evidence(metadata, level)


def require_eval(manifest_path: str | None) -> dict[str, Any]:
    """Validate metadata and actual bytes; never substitute a reference benchmark list."""
    if not manifest_path:
        msg = "eval_pending: the user has not supplied an evaluation manifest"
        raise EvalPendingError(msg)
    path = Path(manifest_path).resolve(strict=True)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("status") != "sealed" or not manifest.get("eval_suite_id") or not manifest.get("revision"):
        msg = "Evaluation manifest must be sealed and have a suite ID and revision"
        raise ContractError(msg)
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        msg = "An evaluation manifest must contain actual files"
        raise ContractError(msg)
    for entry in entries:
        rel = Path(entry["path"])
        if rel.is_absolute() or ".." in rel.parts:
            msg = "Evaluation file paths must stay inside the manifest directory"
            raise ContractError(msg)
        payload = (path.parent / rel).resolve(strict=True)
        if not payload.is_relative_to(path.parent) or file_sha256(payload) != entry.get("sha256"):
            msg = f"Evaluation bytes do not match their manifest: {rel}"
            raise ContractError(msg)
        if not entry.get("revision") or not entry.get("extraction_policy_version"):
            msg = "Each evaluation input needs a revision and extraction policy"
            raise ContractError(msg)
    return {**manifest, "manifest_sha256": file_sha256(path)}
