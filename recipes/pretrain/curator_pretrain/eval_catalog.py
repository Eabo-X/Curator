# SPDX-License-Identifier: Apache-2.0
"""The requested eval union is a coverage contract, not materialized eval data."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .contracts import MARIN_COMMIT, ContractError, EvalPendingError, digest, file_sha256

DEFAULT_CATALOG = Path(__file__).resolve().parents[1] / "configs" / "decontamination-union-catalog.json"


def load_catalog(path: Path = DEFAULT_CATALOG) -> dict[str, Any]:
    path = path.resolve(strict=True)
    catalog = json.loads(path.read_text(encoding="utf-8"))
    _validate_catalog(catalog)
    return {**catalog, "catalog_sha256": file_sha256(path)}


def _validate_catalog(catalog: dict[str, Any]) -> None:
    if (
        catalog.get("schema_version") != "1.0"
        or catalog.get("kind") != "decontamination_union_catalog"
        or catalog.get("marin_commit") != MARIN_COMMIT
    ):
        msg = "Unsupported evaluation union catalog or Marin revision"
        raise ContractError(msg)
    targets = catalog.get("union_targets", [])
    identities = [item.get("id") for item in targets]
    if not targets or not all(identities) or len(set(identities)) != len(identities):
        msg = "Evaluation targets need distinct, nonempty identities"
        raise ContractError(msg)
    if len(targets) != catalog.get("statistics", {}).get("union_target_entries"):
        msg = "Evaluation catalog target count does not match its declared inventory"
        raise ContractError(msg)
    baseline = json.loads(DEFAULT_CATALOG.read_text(encoding="utf-8"))
    by_id = {item["id"]: item for item in targets}
    for required in baseline["union_targets"]:
        supplied = by_id.get(required["id"], {})
        if required.get("required_in_union") and (
            not supplied.get("required_in_union")
            or any(supplied.get(key) != required.get(key) for key in ("requested_scope", "scope"))
        ):
            msg = "A custom catalog may extend the requested union, but cannot drop a required target or narrow its scope"
            raise ContractError(msg)


def catalog_status(path: Path = DEFAULT_CATALOG) -> dict[str, Any]:
    catalog = load_catalog(path)
    return {
        "status": "eval_pending",
        "catalog_sha256": catalog["catalog_sha256"],
        "required_targets": sum(item.get("required_in_union", False) for item in catalog["union_targets"]),
        "project_requirements": catalog["statistics"]["project_requirements"],
        "catalog_is_materialized_eval": False,
        "promotion_allowed": False,
        "requirements": catalog["required_before_sealing"],
    }


def manifest_template(path: Path = DEFAULT_CATALOG) -> dict[str, Any]:
    catalog = load_catalog(path)
    return {
        "schema_version": "2.0",
        "kind": "decontamination_eval_manifest",
        "status": "draft_unmaterialized",
        "eval_suite_id": None,
        "revision": None,
        "catalog_sha256": catalog["catalog_sha256"],
        "targets": [
            {
                "target_id": item["id"],
                "name": item["name"],
                "scope_sha256": digest(item),
                "required_scope": item.get("requested_scope") or item.get("scope"),
                "coverage": "pending",
                "expected_records": None,
                "scope_details": {},
                "coverage_report": {"path": None, "sha256": None},
            }
            for item in catalog["union_targets"]
            if item.get("required_in_union", False)
        ],
        "files": [],
    }


def _inside(root: Path, entry: dict[str, Any]) -> Path:
    name = entry.get("path")
    if not isinstance(name, str) or not name:
        msg = "Materialized evaluation inputs need a relative path"
        raise ContractError(msg)
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        msg = "Evaluation paths must stay inside the manifest directory"
        raise ContractError(msg)
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file() or file_sha256(path) != entry.get("sha256"):
        msg = f"Evaluation bytes do not match their manifest: {name}"
        raise ContractError(msg)
    return path


def _count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _validated_targets(manifest: dict[str, Any], required: dict[str, Any], root: Path) -> dict[str, Any]:
    targets = manifest.get("targets", [])
    if not isinstance(targets, list) or any(not isinstance(item, dict) for item in targets):
        msg = "Evaluation target coverage must be an explicit list"
        raise ContractError(msg)
    by_id = {item.get("target_id"): item for item in targets}
    if len(by_id) != len(targets) or set(by_id) != set(required):
        msg = "Sealed evaluation coverage must include every union target exactly once; no best-effort skips"
        raise ContractError(msg)
    for identity, target in by_id.items():
        if (
            target.get("scope_sha256") != digest(required[identity])
            or target.get("coverage") != "complete"
            or not _count(target.get("expected_records"))
            or not isinstance(target.get("scope_details"), dict)
            or not target["scope_details"]
        ):
            msg = f"Full scope, positive expected count and task/split/length/seed details are required: {identity}"
            raise ContractError(msg)
        report_path = _inside(root, target.get("coverage_report", {}))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if any(
            report.get(key) != expected
            for key, expected in {
                "target_id": identity,
                "scope_sha256": target["scope_sha256"],
                "expected_records": target["expected_records"],
                "scope_details_sha256": digest(target["scope_details"]),
                "status": "scope_reviewed",
            }.items()
        ):
            msg = "Coverage report must attest the same target, full scope and expected inventory"
            raise ContractError(msg)
    return by_id


def _validated_file(
    entry: dict[str, Any],
    root: Path,
    required: set[str],
    seen_files: set[tuple[str, str]],
    seen_records: dict[str, set[str]],
) -> tuple[str, int]:
    if not isinstance(entry, dict):
        msg = "Evaluation file entries must be objects"
        raise ContractError(msg)
    identity = entry.get("target_id")
    if identity not in required:
        msg = "Evaluation file references an unknown or undeclared union target"
        raise ContractError(msg)
    payload = _inside(root, entry)
    key = identity, str(payload)
    if key in seen_files:
        msg = "One evaluation file cannot be counted twice for the same target"
        raise ContractError(msg)
    seen_files.add(key)
    if payload.suffix != ".parquet" or not all(
        isinstance(entry.get(field), str) and entry[field]
        for field in ("dataset_id", "revision", "split", "extraction_policy_version", "text_field", "record_id_field")
    ):
        msg = "Eval files need Parquet, dataset/revision/split, extraction version and text/ID fields"
        raise ContractError(msg)
    parquet = pq.ParquetFile(payload)
    if not _count(entry.get("record_count")) or parquet.metadata.num_rows != entry["record_count"]:
        msg = "Evaluation Parquet row count differs from the declared positive record count"
        raise ContractError(msg)
    for batch in parquet.iter_batches(columns=[entry["text_field"], entry["record_id_field"]]):
        for row in batch.to_pylist():
            text, record_id = row[entry["text_field"]], row[entry["record_id_field"]]
            if not isinstance(text, str) or not text.strip() or not isinstance(record_id, str) or not record_id:
                msg = "Evaluation text and record ID must be nonempty strings"
                raise ContractError(msg)
            if record_id in seen_records[identity]:
                msg = "Evaluation record IDs must be unique within each union target"
                raise ContractError(msg)
            seen_records[identity].add(record_id)
    return identity, entry["record_count"]


def check_eval_manifest(manifest_path: str | None, catalog_path: Path = DEFAULT_CATALOG) -> dict[str, Any]:
    if not manifest_path:
        msg = "eval_pending: catalog supplied; actual sealed evaluation files are still missing"
        raise EvalPendingError(msg)
    path = Path(manifest_path).resolve(strict=True)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("status") != "sealed":
        msg = "eval_pending: the union has not been materialized and sealed"
        raise EvalPendingError(msg)
    catalog = load_catalog(catalog_path)
    required = {item["id"]: item for item in catalog["union_targets"] if item.get("required_in_union", False)}
    if (
        manifest.get("schema_version") != "2.0"
        or manifest.get("kind") != "decontamination_eval_manifest"
        or not manifest.get("eval_suite_id")
        or not manifest.get("revision")
        or manifest.get("catalog_sha256") != catalog["catalog_sha256"]
    ):
        msg = "A sealed eval manifest must pin this union catalog, suite and revision"
        raise ContractError(msg)
    by_id = _validated_targets(manifest, required, path.parent)
    files = manifest.get("files", [])
    if not isinstance(files, list) or not files:
        msg = "A sealed evaluation union requires actual Parquet files"
        raise ContractError(msg)
    counts = dict.fromkeys(required, 0)
    seen_files: set[tuple[str, str]] = set()
    seen_records: dict[str, set[str]] = {identity: set() for identity in required}
    for entry in files:
        identity, count = _validated_file(entry, path.parent, set(required), seen_files, seen_records)
        counts[identity] += count
    if any(counts[identity] != by_id[identity]["expected_records"] for identity in required):
        msg = "Evaluation files do not cover the complete expected record inventory of every target"
        raise ContractError(msg)
    return {
        **manifest,
        "manifest_sha256": file_sha256(path),
        "manifest_directory": str(path.parent),
        "catalog_target_count": len(required),
    }


def verify_frozen_eval(evaluation: object, proof_root: Path, frozen_files: dict[str, Any]) -> None:
    """Recheck sealed evidence without depending on mutable external eval paths."""
    if not isinstance(evaluation, dict):
        msg = "L2 requires the actual evaluation configuration consumed by decontamination"
        raise ContractError(msg)
    decoded = {}
    for name in ("eval_catalog", "eval_manifest"):
        frozen = frozen_files.get(name, {})
        payload = frozen.get("utf8_json")
        if not isinstance(payload, str) or hashlib.sha256(payload.encode("utf-8")).hexdigest() != frozen.get("sha256"):
            msg = "Evaluation evidence needs the original frozen manifest and catalog bytes"
            raise ContractError(msg)
        decoded[name] = json.loads(payload)
    catalog, manifest = decoded["eval_catalog"], decoded["eval_manifest"]
    _validate_catalog(catalog)
    if (
        manifest.get("status") != "sealed"
        or manifest.get("schema_version") != "2.0"
        or manifest.get("kind") != "decontamination_eval_manifest"
        or not manifest.get("eval_suite_id")
        or not manifest.get("revision")
        or manifest.get("catalog_sha256") != frozen_files["eval_catalog"]["sha256"]
        or evaluation.get("manifest_sha256") != frozen_files["eval_manifest"]["sha256"]
        or {key: evaluation.get(key) for key in manifest} != manifest
    ):
        msg = "Decontamination did not consume this exact sealed evaluation union"
        raise ContractError(msg)
    local = deepcopy(manifest)
    for target in local["targets"]:
        report = target["coverage_report"]
        report["path"] = f"eval-index/sealed-coverage/{report['sha256']}.json"
    for entry in local["files"]:
        entry["path"] = f"eval-index/sealed-inputs/{entry['sha256']}.parquet"
    required = {item["id"]: item for item in catalog["union_targets"] if item.get("required_in_union", False)}
    by_id = _validated_targets(local, required, proof_root)
    counts = dict.fromkeys(required, 0)
    seen_files: set[tuple[str, str]] = set()
    seen_records: dict[str, set[str]] = {identity: set() for identity in required}
    for entry in local["files"]:
        identity, count = _validated_file(entry, proof_root, set(required), seen_files, seen_records)
        counts[identity] += count
    if any(counts[identity] != by_id[identity]["expected_records"] for identity in required):
        msg = "Frozen evaluation evidence omits required records"
        raise ContractError(msg)
