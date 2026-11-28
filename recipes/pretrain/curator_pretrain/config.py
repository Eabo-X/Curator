# SPDX-License-Identifier: Apache-2.0
"""Configuration shared by the NeMo workflow and the explicit CPU reference."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ._vendor.marin_cluster import ClusterDedupParams
from .contracts import MARIN_COMMIT, ContractError, assert_level
from .dedup import MinHashParams
from .extensions import SLOTS
from .mix import DOMAIN_COUNT

RECIPE_DIR = Path(__file__).resolve().parents[1]
REPOSITORY = RECIPE_DIR.parents[1]
MAX_BOUNDED_RECORDS = 100_000
SECTION_KEYS = {
    "execution": {"backend", "executor_config"},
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
    execution = config.get("execution", {})
    if execution.get("backend", "xenna") not in {"xenna", "ray_data"} or not isinstance(
        execution.get("executor_config", {}), dict
    ):
        msg = "Execution requires the native xenna/ray_data backend and an executor_config object"
        raise ContractError(msg)
    _bounds(config)
    _validate_extensions(config.get("extensions", {}))


def _validate_extensions(settings: object) -> None:
    if not isinstance(settings, dict) or set(settings) - (SLOTS | {"modules"}):
        msg = "Unknown extension slot or invalid extensions object"
        raise ContractError(msg)
    modules = settings.get("modules", [])
    if not isinstance(modules, list) or any(
        not isinstance(module, str) or not re.fullmatch(r"curator_pretrain(?:\.[A-Za-z_]\w*)+", module)
        for module in modules
    ):
        msg = "Extension modules must be explicit curator_pretrain module names"
        raise ContractError(msg)
    for slot in SLOTS:
        value = settings.get(slot, [] if slot == "after_clean" else None)
        selections = value if slot == "after_clean" else ([value] if value is not None else [])
        if not isinstance(selections, list):
            msg = "after_clean must be an ordered list of component selections"
            raise ContractError(msg)
        for selection in selections:
            if (
                not isinstance(selection, dict)
                or set(selection) - {"name", "version", "parameters"}
                or not all(isinstance(selection.get(key), str) and selection[key] for key in ("name", "version"))
                or not isinstance(selection.get("parameters", {}), dict)
            ):
                msg = "A component selection needs name, version and a parameters object"
                raise ContractError(msg)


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


def validate_main_sources(config: dict[str, Any]) -> None:
    if any(Path(name).suffix != ".parquet" for source in config["sources"] for name in source["files"]):
        msg = "The main pipeline accepts Parquet source shards only; convert external formats with a provenance-preserving adapter"
        raise ContractError(msg)


def load_config(path: Path, *, check_files: bool = True, require_sources: bool = True) -> dict[str, Any]:  # noqa: C901
    path = path.resolve(strict=True)
    config = json.loads(path.read_text(encoding="utf-8"))
    allowed = {
        "schema_version",
        "execution",
        "extensions",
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
    if not config.get("tracking_root") or (require_sources and not config.get("sources")):
        msg = "tracking_root and a non-empty source list are required"
        raise ContractError(msg)
    config.setdefault("sources", [])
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
