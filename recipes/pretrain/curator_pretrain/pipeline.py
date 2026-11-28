# SPDX-License-Identifier: Apache-2.0
"""Bounded local coordinator for stages 1/2, stopping at the evaluation gate."""

from __future__ import annotations

import base64
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq

from ._vendor.marin_cluster import ClusterDedupParams
from .artifacts import ArtifactStore, Snapshot, capture_code
from .contracts import MARIN_COMMIT, ArtifactRef, ContractError, assert_level, digest, file_sha256
from .dedup import (
    MinHashParams,
    cluster_candidates,
    content_id,
    mark_exact,
    minhash_attributes,
    select_dedup_preview,
    verify_candidates,
)
from .mix import DOMAIN_COUNT

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

RECIPE_DIR = Path(__file__).resolve().parents[1]
REPOSITORY = RECIPE_DIR.parents[1]
MAX_BOUNDED_RECORDS = 100_000
SECTION_KEYS = {
    "limits": {"max_records", "max_input_bytes"},
    "dedup": {"reference_commit", "max_whitespace_run_chars", "minhash", "verification"},
    "quality": {
        "profile",
        "alternative_profile",
        "bucket_method",
        "percentiles",
        "reference_pool_artifact_id",
        "scoring_model_revisions",
        "tokenizer_id",
        "tokenizer_revision",
    },
    "domains": {"method", "fine_clusters", "semantic_domains", "embedding_model_revision", "mapping_artifact_id"},
    "mix": {
        "structure",
        "initialization",
        "base_checkpoint",
        "base_checkpoint_revision",
        "effective_token_budget",
        "seed",
        "maximum_exposure",
    },
}


def _bounds(config: dict[str, Any]) -> tuple[int, int]:
    limits = config.get("limits", {})
    records, size = limits.get("max_records", 5000), limits.get("max_input_bytes", 67_108_864)
    if (
        not isinstance(records, int)
        or isinstance(records, bool)
        or not 1 <= records <= MAX_BOUNDED_RECORDS
        or not isinstance(size, int)
        or isinstance(size, bool)
        or size < 1
    ):
        msg = "Bounded limits require max_records between 1 and 100000 and positive integer max_input_bytes"
        raise ContractError(msg)
    return records, size


def _validate_sections(config: dict[str, Any]) -> None:
    for name, keys in SECTION_KEYS.items():
        section = config.get(name, {})
        if not isinstance(section, dict) or set(section) - keys:
            msg = f"Unknown or invalid settings in {name!r}; unsupported settings cannot be silently ignored"
            raise ContractError(msg)
    _bounds(config)


def _config_path(value: str, folder: Path, *, strict: bool = False) -> str:
    if not isinstance(value, str) or not value:
        msg = "Configured paths must be nonempty strings"
        raise ContractError(msg)
    return str((folder / Path(value).expanduser()).resolve(strict=strict))


def _source_paths(source: dict[str, Any], folder: Path, physical_files: set[Path], *, check_files: bool) -> None:
    source["files"] = [_config_path(name, folder, strict=check_files) for name in source["files"]]
    for filename in source["files"]:
        resolved = Path(filename)
        if resolved in physical_files:
            msg = "One physical input file is registered more than once"
            raise ContractError(msg)
        physical_files.add(resolved)
        if resolved.suffix not in {".jsonl", ".parquet"}:
            msg = "The bounded reader supports .jsonl and .parquet; use a Curator extraction adapter otherwise"
            raise ContractError(msg)
        if check_files and not resolved.is_file():
            msg = f"Input is not a regular file: {resolved}"
            raise ContractError(msg)


def _source_metadata(source: dict[str, Any]) -> None:
    for name in ("revision", "language", "id_field", "upstream_level"):
        value = source.get(name)
        if value is not None and (not isinstance(value, str) or not value):
            msg = f"Source {name!r} must be a nonempty string or null"
            raise ContractError(msg)
    if not isinstance(source.get("text_field", "text"), str) or not source.get("text_field", "text"):
        msg = "text_field must name a nonempty source column"
        raise ContractError(msg)
    assert_level("L1", source.get("data_types", ["other"]))


def load_config(path: Path, *, check_files: bool = True) -> dict[str, Any]:  # noqa: C901
    path = path.resolve(strict=True)
    config = json.loads(path.read_text(encoding="utf-8"))
    allowed = {
        "schema_version",
        "tracking_root",
        "sources",
        "limits",
        "dedup",
        "eval_manifest",
        "quality",
        "domains",
        "mix",
    }
    if not isinstance(config, dict) or set(config) - allowed or config.get("schema_version") != "1.0":
        msg = "Unknown configuration keys or schema_version"
        raise ContractError(msg)
    if not config.get("tracking_root") or not config.get("sources"):
        msg = "tracking_root and a non-empty source list are required"
        raise ContractError(msg)
    _validate_sections(config)
    config["tracking_root"] = _config_path(config["tracking_root"], path.parent)
    if config.get("eval_manifest") is not None:
        config["eval_manifest"] = _config_path(config["eval_manifest"], path.parent)
    if not isinstance(config["sources"], list):
        msg = "sources must be a list"
        raise ContractError(msg)
    names, physical_files = set(), set()
    for source in config["sources"]:
        source_allowed = {
            "source_id",
            "revision",
            "files",
            "text_field",
            "id_field",
            "language",
            "data_types",
            "upstream_level",
        }
        if (
            not isinstance(source, dict)
            or set(source) - source_allowed
            or not isinstance(source.get("source_id"), str)
            or not source["source_id"]
            or not isinstance(source.get("files"), list)
            or not source["files"]
        ):
            msg = "Invalid source configuration"
            raise ContractError(msg)
        if source["source_id"] in names:
            msg = "Duplicate source_id"
            raise ContractError(msg)
        names.add(source["source_id"])
        _source_metadata(source)
        _source_paths(source, path.parent, physical_files, check_files=check_files)
    if config.get("dedup", {}).get("reference_commit", MARIN_COMMIT) != MARIN_COMMIT:
        msg = "This recipe is pinned to a specific Marin reference"
        raise ContractError(msg)
    minhash = config.get("dedup", {}).get("minhash", {})
    verification = config.get("dedup", {}).get("verification", {})
    if (
        not isinstance(minhash, dict)
        or not isinstance(verification, dict)
        or set(minhash) - set(MinHashParams.__dataclass_fields__)
        or set(verification) - set(ClusterDedupParams.model_fields)
    ):
        msg = "Unknown dedup kernel parameter"
        raise ContractError(msg)
    MinHashParams(**minhash)
    ClusterDedupParams(**verification)
    if config.get("domains", {}).get("semantic_domains", DOMAIN_COUNT) != DOMAIN_COUNT:
        msg = "The agreed main pipeline uses exactly twenty semantic domains"
        raise ContractError(msg)
    if config.get("quality", {}).get("bucket_method", "percentile") != "percentile":
        msg = "The main quality policy uses percentile buckets"
        raise ContractError(msg)
    return config


def _source_inventory(source: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "file_order": index,
            "name": Path(name).name,
            "bytes": Path(name).stat().st_size,
            "sha256": file_sha256(Path(name)),
        }
        for index, name in enumerate(sorted(source["files"]))
    ]


def _read_raw(folder: Path, files: list[dict[str, Any]]) -> Iterator[tuple[dict[str, Any], Any, str | None]]:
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


def _lineage(snapshot: Snapshot, input_ref: ArtifactRef, rows: list[dict[str, Any]], role: str = "data") -> None:
    snapshot.write_rows(
        "lineage",
        [
            {
                "input_artifact_id": input_ref.artifact_id,
                "input_record_id": row["trace_record_id"],
                "output_artifact_id": snapshot.application.artifact_id,
                "output_record_id": row["trace_record_id"],
                "output_role": role,
                "application_id": snapshot.application.application_id,
                "relation": "derived_from",
            }
            for row in rows
        ],
    )


def _merge_attributes(rows: list[dict[str, Any]], attributes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    mapping = {a["trace_record_id"]: a for a in attributes}
    if (
        len(attributes) != len(rows)
        or len(mapping) != len(rows)
        or set(mapping) != {r["trace_record_id"] for r in rows}
    ):
        msg = "Attributes are not a complete keyed mapping of the input records"
        raise ContractError(msg)
    return [{**row, **mapping[row["trace_record_id"]]} for row in rows]


class MainPipeline:
    """The bounded executor is explicit; it never represents a GPU-scale production run."""

    def __init__(self, config: dict[str, Any], *, resume_run_id: str | None = None):
        self.config = config
        if not (REPOSITORY / ".git").exists():
            msg = "Run the coordinator from an editable Git checkout so code and source snapshots can be captured"
            raise ContractError(msg)
        if Path(config["tracking_root"]).resolve().is_relative_to(REPOSITORY):
            msg = "Data, run outputs and checkpoints must be outside the source repository"
            raise ContractError(msg)
        _validate_sections(config)
        self.max_records, self.max_input_bytes = _bounds(config)
        self.store = ArtifactStore(config["tracking_root"])
        if resume_run_id:
            previous = self.store.run_info(resume_run_id)
            code, _, _ = capture_code(REPOSITORY, RECIPE_DIR)
            if previous["config"] != config or previous["code"] != code:
                msg = "Resume requires exactly the original configuration, code and dependencies"
                raise ContractError(msg)
            self.run_id = resume_run_id
        else:
            self.run_id = self.store.create_run(config, REPOSITORY, RECIPE_DIR)
        self.resuming = resume_run_id is not None

    def _execute(
        self,
        operation: str,
        parameters: dict[str, Any],
        inputs: tuple[ArtifactRef, ...],
        callback: Callable[[Snapshot], dict[str, Any]],
        source_slug: str | None = None,
    ) -> ArtifactRef:
        app = None
        if self.resuming:
            folder = self.store.root / "runs" / self.run_id / "applications"
            for path in folder.glob("*/application.json"):
                existing = self.store.load_application(self.run_id, path.parent.name)
                if existing.operation != operation:
                    continue
                if existing.parameters != parameters or existing.inputs != inputs:
                    msg = "Resume input contents or operation parameters changed; start a new run"
                    raise ContractError(msg)
                app = existing
                target = self.store.root / app.relative_path
                if (target / "_SUCCESS").exists():
                    ref = ArtifactRef(app.artifact_id, app.relative_path, file_sha256(target / "manifest.json"))
                    self.store.verify(ref)
                    self.store.register(ref)
                    return ref
        app = app or self.store.new_application(self.run_id, operation, parameters, inputs, source_slug)
        snapshot = self.store.start_attempt(app)
        try:
            metadata = callback(snapshot)
            return snapshot.commit({"execution_mode": "bounded_local", **metadata})
        except BaseException as exc:
            self.store.event(
                self.run_id,
                "attempt_cancelled" if isinstance(exc, KeyboardInterrupt) else "attempt_failed",
                application_id=app.application_id,
                attempt_id=snapshot.attempt_id,
                error_type=type(exc).__name__,
                message=str(exc),
            )
            raise

    def _ingest(self, source: dict[str, Any], inventory: list[dict[str, Any]]) -> ArtifactRef:
        snapshot_id = "snapshot_" + digest(
            {"source": source["source_id"], "revision": source.get("revision"), "files": inventory}
        )
        parameters = {"source_id": source["source_id"], "revision": source.get("revision"), "files": inventory}

        def apply(snapshot: Snapshot) -> dict[str, Any]:
            for item, filename in zip(inventory, sorted(source["files"]), strict=True):
                snapshot.copy_raw(Path(filename), f"{item['file_order']:06d}-{item['name']}", item["sha256"])
            provenance = {
                **parameters,
                "source_snapshot_id": snapshot_id,
                "actual_input_paths": source["files"],
                "upstream_level": source.get("upstream_level"),
                "data_types": source.get("data_types", ["other"]),
                "level": "L1",
            }
            (snapshot.work / ".provenance.json").write_text(
                json.dumps(provenance, ensure_ascii=False, indent=2) + "\n"
            )
            return provenance

        return self._execute(
            "ingest:" + source["source_id"], parameters, (), apply, "source_" + digest(source["source_id"])[:16]
        )

    def _normalize(self, source: dict[str, Any], raw: ArtifactRef) -> ArtifactRef:
        raw_manifest = self.store.verify(raw)
        provenance = raw_manifest["metadata"]

        def apply(snapshot: Snapshot) -> dict[str, Any]:
            rows, errors = [], []
            for locator, payload, error in _read_raw(self.store.root / raw.relative_path, provenance["files"]):
                if len(rows) + len(errors) >= self.max_records:
                    msg = "Bounded record limit exceeded; configure a distributed adapter for larger data"
                    raise ContractError(msg)
                identity = digest({"snapshot": provenance["source_snapshot_id"], "locator": locator})
                base = {
                    "trace_record_id": identity,
                    "trace_source_snapshot_id": provenance["source_snapshot_id"],
                    "trace_source_id": source["source_id"],
                    "trace_source_locator": json.dumps(locator, sort_keys=True),
                    "level": "L1",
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
            snapshot.write_rows("data", rows)
            snapshot.write_rows("errors", errors)
            snapshot.write_rows(
                "decisions",
                [
                    {"trace_record_id": r["trace_record_id"], "decision": "error", "reason_code": r["reason_code"]}
                    for r in errors
                ],
            )
            _lineage(snapshot, raw, rows)
            _lineage(snapshot, raw, errors, "errors")
            return {
                "level": "L1",
                "input_records": len(rows) + len(errors),
                "error_records": len(errors),
                "source_id": source["source_id"],
            }

        parameters = {
            key: source.get(key) for key in ("source_id", "text_field", "id_field", "language", "data_types")
        }
        return self._execute("normalize:" + source["source_id"], parameters, (raw,), apply)

    def _clean(self, source: dict[str, Any], normalized: ArtifactRef) -> ArtifactRef:
        cap = self.config.get("dedup", {}).get("max_whitespace_run_chars", 128)
        if not isinstance(cap, int) or cap < 1:
            msg = "Whitespace cap must be a positive integer"
            raise ContractError(msg)

        def apply(snapshot: Snapshot) -> dict[str, Any]:
            rows, rejected, decisions = [], [], []
            for row in self.store.read_rows(normalized):
                text = re.sub(r"\s{" + str(cap + 1) + r",}", lambda m: m.group(0)[:cap], row["text"])
                result = {**row, "text": text, "trace_content_hash": content_id(text), "level": "L2"}
                keep = bool(text.strip())
                (rows if keep else rejected).append(result)
                decisions.append(
                    {
                        "trace_record_id": row["trace_record_id"],
                        "decision": "keep" if keep else "reject",
                        "reason_code": "nonempty_text" if keep else "empty_text",
                    }
                )
            snapshot.write_rows("data", rows)
            snapshot.write_rows("rejected", rejected)
            snapshot.write_rows("decisions", decisions)
            _lineage(snapshot, normalized, rows)
            _lineage(snapshot, normalized, rejected, "rejected")
            return {
                "level": "L2",
                "decontamination_status": "eval_pending",
                "cleaning_profile": "marin_whitespace_only",
            }

        return self._execute("clean:" + source["source_id"], {"max_whitespace_run_chars": cap}, (normalized,), apply)

    def run(self, until: str = "verify") -> dict[str, Any]:
        try:
            return self._run(until)
        except BaseException as exc:
            self.store.event(
                self.run_id,
                "run_cancelled" if isinstance(exc, KeyboardInterrupt) else "run_failed",
                error_type=type(exc).__name__,
                message=str(exc),
            )
            raise

    def _run(self, until: str) -> dict[str, Any]:  # noqa: C901,PLR0915
        if until not in {"normalize", "exact", "verify"}:
            msg = "The executable boundary is normalize/exact/verify; downstream execution is gated"
            raise ContractError(msg)
        input_bytes = sum(Path(name).stat().st_size for source in self.config["sources"] for name in source["files"])
        if input_bytes > self.max_input_bytes:
            msg = "Bounded byte limit exceeded; use the distributed deployment path"
            raise ContractError(msg)
        inventories = [_source_inventory(source) for source in self.config["sources"]]
        if sum(item["bytes"] for items in inventories for item in items) > self.max_input_bytes:
            msg = "Bounded byte limit exceeded; use the distributed deployment path"
            raise ContractError(msg)
        normalized, cleaned = [], []
        for source, inventory in zip(self.config["sources"], inventories, strict=True):
            raw = self._ingest(source, inventory)
            normalized.append(self._normalize(source, raw))
            if until != "normalize":
                cleaned.append(self._clean(source, normalized[-1]))
        if until == "normalize":
            return self._finish(normalized, "stopped_after_normalize")

        def merge(snapshot: Snapshot) -> dict[str, Any]:
            count = 0
            for ref in cleaned:
                rows = self.store.read_rows(ref)
                count += len(rows)
                if count > self.max_records:
                    msg = "Combined sources exceed the bounded record limit"
                    raise ContractError(msg)
                snapshot.write_rows("data", rows)
                _lineage(snapshot, ref, rows)
            return {"level": "L2", "decontamination_status": "eval_pending"}

        union = self._execute(
            "merge_sources",
            {"source_order": sorted(s["source_id"] for s in self.config["sources"])},
            tuple(cleaned),
            merge,
        )

        def exact(snapshot: Snapshot) -> dict[str, Any]:
            rows = self.store.read_rows(union)
            attrs = mark_exact(rows)
            snapshot.write_rows("data", _merge_attributes(rows, attrs))
            snapshot.write_rows("attributes", attrs)
            _lineage(snapshot, union, rows)
            return {"level": "L2", "reference_commit": MARIN_COMMIT, "decontamination_status": "eval_pending"}

        exact_ref = self._execute(
            "exact_mark", {"canonical_order": ["source_name", "file_order", "row_group", "row_index"]}, (union,), exact
        )
        if until == "exact":
            return self._finish([exact_ref], "stopped_after_exact")
        params = MinHashParams(**self.config.get("dedup", {}).get("minhash", {}))

        def minhash(snapshot: Snapshot) -> dict[str, Any]:
            rows = self.store.read_rows(exact_ref)
            attrs = minhash_attributes(rows, params)
            snapshot.write_rows("data", _merge_attributes(rows, attrs))
            snapshot.write_rows("attributes", attrs)
            _lineage(snapshot, exact_ref, rows)
            return {"level": "L2", "reference_commit": MARIN_COMMIT, "decontamination_status": "eval_pending"}

        signature_ref = self._execute("minhash_lsh", asdict(params), (exact_ref,), minhash)

        def fuzzy(snapshot: Snapshot) -> dict[str, Any]:
            rows = self.store.read_rows(signature_ref)
            attrs = cluster_candidates(rows, self.store.read_rows(signature_ref, "attributes"))
            snapshot.write_rows("data", _merge_attributes(rows, attrs))
            snapshot.write_rows("attributes", attrs)
            _lineage(snapshot, signature_ref, rows)
            return {
                "level": "L2",
                "reference_commit": MARIN_COMMIT,
                "decontamination_status": "eval_pending",
                "cc_backend": "bounded_union_find",
            }

        candidate_ref = self._execute(
            "fuzzy_candidates", {"cc_backend": "bounded_union_find"}, (signature_ref,), fuzzy
        )
        verify_params = ClusterDedupParams(**self.config.get("dedup", {}).get("verification", {}))

        def verify(snapshot: Snapshot) -> dict[str, Any]:
            rows = self.store.read_rows(candidate_ref)
            attrs = verify_candidates(rows, self.store.read_rows(candidate_ref, "attributes"), verify_params)
            snapshot.write_rows("data", _merge_attributes(rows, attrs))
            snapshot.write_rows("attributes", attrs)
            _lineage(snapshot, candidate_ref, rows)
            return {"level": "L2", "reference_commit": MARIN_COMMIT, "decontamination_status": "eval_pending"}

        verified = self._execute("fuzzy_verify", verify_params.model_dump(), (candidate_ref,), verify)

        def preview(snapshot: Snapshot) -> dict[str, Any]:
            rows = self.store.read_rows(verified)
            kept, rejected, decisions = select_dedup_preview(rows)
            snapshot.write_rows("data", kept)
            snapshot.write_rows("rejected", rejected)
            snapshot.write_rows("decisions", decisions)
            _lineage(snapshot, verified, kept)
            _lineage(snapshot, verified, rejected, "rejected")
            return {
                "level": "L2",
                "decontamination_status": "eval_pending",
                "eligible_for_training": False,
                "policy": "marin_fuzzy_exemptions_v1",
            }

        result = self._execute("dedup_preview", {"policy": "marin_fuzzy_exemptions_v1"}, (verified,), preview)
        return self._finish([result], "eval_pending")

    def _finish(self, refs: list[ArtifactRef], status: str) -> dict[str, Any]:
        result = {
            "pipeline_run_id": self.run_id,
            "status": status,
            "artifacts": [ref.to_dict() for ref in refs],
            "downstream_execution": "not_started",
        }
        self.store.event(self.run_id, "run_boundary", **{k: v for k, v in result.items() if k != "pipeline_run_id"})
        return result
