# SPDX-License-Identifier: Apache-2.0
"""Versioned semantic policies; source names select policies only in configuration."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from ._vendor.marin_cluster import ClusterDedupParams
from ._vendor.marin_decon import MIN_SHORT_EXACT_TOKENS
from .contracts import MARIN_COMMIT, ContractError, digest, file_sha256
from .dedup import MinHashParams

DEFAULT_PROFILES = Path(__file__).resolve().parents[1] / "configs" / "marin-profiles.json"


def _overlay(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in overrides.items():
        if key not in result:
            msg = f"Unknown processing-profile parameter: {key}"
            raise ContractError(msg)
        if isinstance(result[key], dict):
            if not isinstance(value, dict):
                msg = f"Profile section {key} must be an object"
                raise ContractError(msg)
            result[key] = _overlay(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _positive(value: object, name: str) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        msg = f"{name} must be a positive integer"
        raise ContractError(msg)


def validate_policy(policy: dict[str, Any]) -> None:
    normalize = policy["normalize"]
    _positive(normalize["max_whitespace_run_chars"], "max_whitespace_run_chars")
    _positive(normalize["target_partition_bytes"], "target_partition_bytes")
    if (
        normalize["dedup_mode"] not in {"exact", "none"}
        or not isinstance(normalize["bare"], bool)
        or not isinstance(normalize["drop_fields"], list)
        or any(not isinstance(field, str) or not field for field in normalize["drop_fields"])
        or normalize["text_conversion"] != "utf8_replace_else_str"
    ):
        msg = "Invalid Marin normalization policy"
        raise ContractError(msg)
    dedup = policy["dedup"]
    MinHashParams(**dedup["minhash"])
    ClusterDedupParams(**dedup["verification"])
    for name, value in dedup["limits"].items():
        _positive(value, name)
    if not isinstance(dedup["keep_fuzzy_duplicates"], bool):
        msg = "keep_fuzzy_duplicates must be a boolean"
        raise ContractError(msg)
    decon = policy["decontamination"]
    for name in ("ngram_length", "min_matched_features", "estimated_feature_count", "min_short_exact_tokens"):
        _positive(decon[name], name)
    if (
        decon["mode"] != "word_ngram"
        or decon["min_short_exact_tokens"] != MIN_SHORT_EXACT_TOKENS
        or decon["feature_hash"] != "blake2b_64_big_endian"
        or decon["stride"] != 0
        or not isinstance(decon["paragraph_delimiter"], str)
        or not decon["paragraph_delimiter"]
        or not 0 < decon["false_positive_rate"] < 1
        or not 0 <= decon["overlap_threshold"] <= 1
    ):
        msg = "Unsupported decontamination feature semantics"
        raise ContractError(msg)
    df = decon["common_features"]
    for name, value in df.items():
        if name not in {"source_common_fraction", "sample_order"}:
            _positive(value, name)
    if df["sample_order"] != "normalized_shard_then_row":
        msg = "Marin common-feature samples consume sorted normalized shards in their stored row order"
        raise ContractError(msg)
    if not 0 <= df["source_common_fraction"] <= 1 or df["global_sample_docs"] < df["source_sample_docs"]:
        msg = "Invalid common-feature document-frequency policy"
        raise ContractError(msg)


def load_profiles(path: Path = DEFAULT_PROFILES) -> dict[str, Any]:
    path = path.resolve(strict=True)
    blob = json.loads(path.read_text(encoding="utf-8"))
    expected = {"schema_version", "reference_commit", "default_profile", "defaults", "profiles", "source_bindings"}
    if not isinstance(blob, dict) or set(blob) != expected or blob["schema_version"] != "1.0":
        msg = "Invalid processing profiles schema"
        raise ContractError(msg)
    if blob["reference_commit"] != MARIN_COMMIT:
        msg = "Processing profiles must name the pinned Marin commit"
        raise ContractError(msg)
    baseline = json.loads(DEFAULT_PROFILES.read_text(encoding="utf-8"))["defaults"]
    defaults = _overlay(baseline, blob["defaults"])
    resolved = {}
    for name, spec in blob["profiles"].items():
        if set(spec) != {"version", "description", "overrides"} or not spec["version"] or not spec["description"]:
            msg = "A processing profile needs version, description and overrides"
            raise ContractError(msg)
        policy = _overlay(defaults, spec["overrides"])
        validate_policy(policy)
        resolved[name] = {**spec, "policy": policy, "policy_sha256": digest(policy)}
    if blob["default_profile"] not in resolved or any(v not in resolved for v in blob["source_bindings"].values()):
        msg = "Source bindings and the default must reference defined processing profiles"
        raise ContractError(msg)
    return {**blob, "profiles": resolved, "file_sha256": file_sha256(path)}


def source_profile(config: dict[str, Any], source_id: str) -> dict[str, Any]:
    profiles = config.get("resolved_processing_profiles") or load_profiles()
    source = next((source for source in config.get("sources", []) if source["source_id"] == source_id), {})
    name = source.get("processing_profile") or profiles["source_bindings"].get(source_id, profiles["default_profile"])
    if name not in profiles["profiles"]:
        msg = f"Undefined processing profile: {name}"
        raise ContractError(msg)
    spec = profiles["profiles"][name]
    return {
        "name": name,
        "version": spec["version"],
        "policy_sha256": spec["policy_sha256"],
        "policy": deepcopy(spec["policy"]),
    }


def common_policy(config: dict[str, Any]) -> dict[str, Any]:
    """Candidate generation and decontam have one policy across a comparison Pool."""
    profiles = config.get("resolved_processing_profiles") or load_profiles()
    base = profiles["profiles"][profiles["default_profile"]]["policy"]
    for source in config.get("sources", []):
        policy = source_profile(config, source["source_id"])["policy"]
        left, right = deepcopy(base["dedup"]), deepcopy(policy["dedup"])
        left.pop("keep_fuzzy_duplicates")
        right.pop("keep_fuzzy_duplicates")
        if left != right or base["decontamination"] != policy["decontamination"]:
            msg = "A cross-source Pool must share MinHash, verification and decontamination parameters"
            raise ContractError(msg)
    return deepcopy(base)
