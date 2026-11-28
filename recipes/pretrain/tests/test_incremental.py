# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: S101
"""Real-file coverage for read-only, versioned source update planning."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from curator_pretrain.contracts import ContractError, digest, file_sha256
from curator_pretrain.incremental import build_update_plan
from curator_pretrain.source_adapter import source_inventory

if TYPE_CHECKING:
    from typing import Any


def _shard(path: Path, text: str = "alpha") -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"id": ["row-1"], "text": [text]}), path, compression="NONE")
    return str(path.resolve())


def _source(source_id: str, *files: str) -> dict[str, Any]:
    return {"source_id": source_id, "revision": "r1", "files": list(files), "language": "en", "data_types": ["web"]}


def _config(tmp_path: Path, *sources: dict[str, Any]) -> dict[str, Any]:
    return {"schema_version": "1.0", "tracking_root": str(tmp_path / "tracking"), "sources": list(sources)}


def _updates(plan: dict[str, Any]) -> dict[str, Any]:
    return {source["source_id"]: source for source in plan["sources"]}


def _assert_full_source_processing(update: dict[str, Any]) -> None:
    assert update["required_actions"] == [
        "register_new_dataset_version",
        "ingest_current_source",
        "normalize_full_source",
        "clean_current_source",
    ]
    assert update["reuse_candidates"]["normalized_l1"] is False


def test_first_plan_hashes_real_inputs_and_requires_processing(tmp_path: Path) -> None:
    source = _source("org/source", _shard(tmp_path / "z.parquet"), _shard(tmp_path / "a.parquet"))
    plan = build_update_plan(_config(tmp_path, source))

    assert plan["execution_status"] == "not_started"
    assert plan["update_policy"] == "versioned_sources"
    assert plan["summary"] == {"new": 1, "unchanged": 0, "append": 0, "changed": 0, "removed": 0}
    update = _updates(plan)["org/source"]
    assert update["status"] == "new"
    assert update["files"]["added"] == sorted(source["files"])
    _assert_full_source_processing(update)
    snapshot = plan["snapshot"]
    expected = [
        {"path": path, **item} for path, item in zip(sorted(source["files"]), source_inventory(source), strict=True)
    ]
    assert snapshot["sources"][0]["files"] == expected
    assert snapshot["sha256"] == digest({key: value for key, value in snapshot.items() if key != "sha256"})
    assert not (tmp_path / "tracking").exists()


def test_unchanged_is_only_a_reuse_candidate_not_stage_authorization(tmp_path: Path) -> None:
    filename = _shard(tmp_path / "source.parquet")
    config = _config(tmp_path, _source("org/source", filename))
    previous = build_update_plan(config)
    plan = build_update_plan(config, previous)

    update = _updates(plan)["org/source"]
    assert update["status"] == "unchanged"
    assert update["required_actions"] == []
    assert update["reuse_candidates"] == {"raw_files": [filename], "normalized_l1": True}
    assert update["record_id_effect"] == "unchanged_for_same_normalization"
    assert plan["previous_snapshot_sha256"] == previous["snapshot"]["sha256"]
    assert plan["snapshot"] == previous["snapshot"]
    assert plan["stage_output_reuse"] == "not_evaluated"
    assert plan["downstream_status"] == "dependency_checks_pending"
    assert plan["downstream"]["training_admission"] == "not_evaluated"


def test_new_dataset_preserves_existing_source_as_candidate(tmp_path: Path) -> None:
    first = _source("org/first", _shard(tmp_path / "first.parquet"))
    previous = build_update_plan(_config(tmp_path, first))
    second = _source("org/second", _shard(tmp_path / "second.parquet"))
    plan = build_update_plan(_config(tmp_path, second, first), previous)

    updates = _updates(plan)
    assert updates["org/first"]["status"] == "unchanged"
    assert updates["org/first"]["reuse_candidates"]["normalized_l1"] is True
    assert updates["org/second"]["status"] == "new"
    _assert_full_source_processing(updates["org/second"])
    assert plan["summary"]["new"] == plan["summary"]["unchanged"] == 1
    assert "recompute_cross_source_dedup" in plan["downstream"]["required_actions"]


def test_append_reprocesses_full_source_even_when_old_file_order_changes(tmp_path: Path) -> None:
    original = _shard(tmp_path / "z.parquet")
    config = _config(tmp_path, _source("org/source", original))
    previous = build_update_plan(config)
    added = _shard(tmp_path / "a.parquet")
    config["sources"][0]["files"].append(added)
    plan = build_update_plan(config, previous)

    update = _updates(plan)["org/source"]
    assert update["status"] == "append"
    assert update["files"] == {"added": [added], "unchanged": [original], "modified": [], "removed": []}
    assert update["reuse_candidates"]["raw_files"] == [original]
    assert update["record_id_effect"] == "all_record_ids_change"
    _assert_full_source_processing(update)
    assert previous["snapshot"]["sources"][0]["files"][0]["file_order"] == 0
    assert plan["snapshot"]["sources"][0]["files"][1]["path"] == original
    assert plan["snapshot"]["sources"][0]["files"][1]["file_order"] == 1
    assert plan["snapshot"]["sha256"] != previous["snapshot"]["sha256"]


def test_same_size_content_edit_requires_new_source_processing(tmp_path: Path) -> None:
    filename = _shard(tmp_path / "source.parquet", "alpha")
    config = _config(tmp_path, _source("org/source", filename))
    previous = build_update_plan(config)
    old_file = previous["snapshot"]["sources"][0]["files"][0]
    _shard(Path(filename), "omega")
    assert Path(filename).stat().st_size == old_file["bytes"]
    assert file_sha256(Path(filename)) != old_file["sha256"]

    plan = build_update_plan(config, previous)

    update = _updates(plan)["org/source"]
    assert update["status"] == "changed"
    assert update["files"]["modified"] == [filename]
    assert update["files"]["unchanged"] == []
    assert update["metadata_changed"] is False
    _assert_full_source_processing(update)


def test_deleted_shard_compares_historical_snapshot_without_reading_missing_file(tmp_path: Path) -> None:
    retained = _shard(tmp_path / "retained.parquet")
    removed = _shard(tmp_path / "removed.parquet")
    config = _config(tmp_path, _source("org/source", retained, removed))
    previous = build_update_plan(config)
    config["sources"][0]["files"].remove(removed)
    Path(removed).unlink()

    update = _updates(build_update_plan(config, previous))["org/source"]

    assert update["status"] == "changed"
    assert update["files"]["removed"] == [removed]
    assert update["reuse_candidates"]["raw_files"] == [retained]
    _assert_full_source_processing(update)


def test_removed_source_exits_new_inventory_without_deleting_old_file(tmp_path: Path) -> None:
    kept = _source("org/kept", _shard(tmp_path / "kept.parquet"))
    removed_path = Path(_shard(tmp_path / "removed.parquet"))
    previous = build_update_plan(_config(tmp_path, kept, _source("org/removed", str(removed_path))))
    original_bytes = removed_path.read_bytes()
    original_plan = deepcopy(previous)

    plan = build_update_plan(_config(tmp_path, kept), previous)

    update = _updates(plan)["org/removed"]
    assert update["status"] == "removed"
    assert update["required_actions"] == ["exclude_source_from_new_corpus_version"]
    assert update["reuse_candidates"] == {"raw_files": [], "normalized_l1": False}
    assert [source["source_id"] for source in plan["snapshot"]["sources"]] == ["org/kept"]
    assert removed_path.read_bytes() == original_bytes
    assert previous == original_plan


@pytest.mark.parametrize(("field", "value"), [("revision", "r2"), ("language", "zh"), ("text_field", "body")])
def test_revision_or_normalization_changes_require_source_reprocessing(tmp_path: Path, field: str, value: str) -> None:
    filename = _shard(tmp_path / "source.parquet")
    config = _config(tmp_path, _source("org/source", filename))
    previous = build_update_plan(config)
    config["sources"][0][field] = value

    plan = build_update_plan(config, previous)

    update = _updates(plan)["org/source"]
    assert update["status"] == "changed"
    assert update["metadata_changed"] is True
    assert update["files"]["modified"] == []
    assert update["reuse_candidates"]["raw_files"] == [filename]
    assert update["record_id_effect"] == "recompute_from_source_snapshot_and_locator"
    _assert_full_source_processing(update)
    assert plan["snapshot"]["sha256"] != previous["snapshot"]["sha256"]
    if field == "revision":
        assert previous["snapshot"]["sources"][0]["revision"] == "r1"
        assert plan["snapshot"]["sources"][0]["revision"] == "r2"


def test_same_basename_in_distinct_sources_keeps_separate_file_identity(tmp_path: Path) -> None:
    first = _shard(tmp_path / "one" / "part.parquet")
    second = _shard(tmp_path / "two" / "part.parquet")
    config = _config(tmp_path, _source("org/one", first), _source("org/two", second))
    previous = build_update_plan(config)
    _shard(Path(second), "omega")

    updates = _updates(build_update_plan(config, previous))

    assert updates["org/one"]["status"] == "unchanged"
    assert updates["org/one"]["files"]["unchanged"] == [first]
    assert updates["org/two"]["status"] == "changed"
    assert updates["org/two"]["files"]["modified"] == [second]


@pytest.mark.parametrize("corruption", ["checksum", "schema_version", "file_sha256"])
def test_invalid_previous_snapshot_is_rejected(tmp_path: Path, corruption: str) -> None:
    config = _config(tmp_path, _source("org/source", _shard(tmp_path / "source.parquet")))
    previous = build_update_plan(config)
    snapshot = previous["snapshot"]
    if corruption == "checksum":
        snapshot["sha256"] = "0" * 64
    else:
        if corruption == "schema_version":
            snapshot["schema_version"] = "999.0"
        else:
            snapshot["sources"][0]["files"][0]["sha256"] = "not-a-sha256"
        snapshot["sha256"] = digest({key: value for key, value in snapshot.items() if key != "sha256"})

    with pytest.raises(ContractError):
        build_update_plan(config, previous)


def test_output_is_deterministic_and_does_not_write_or_mutate_inputs(tmp_path: Path) -> None:
    sources = [
        _source("org/z", _shard(tmp_path / "z2.parquet"), _shard(tmp_path / "z1.parquet")),
        _source("org/a", _shard(tmp_path / "a.parquet")),
    ]
    config = _config(tmp_path, *sources)
    previous = build_update_plan(config)
    config_before, previous_before = deepcopy(config), deepcopy(previous)
    files_before = {
        path: (file_sha256(path), path.stat().st_mtime_ns) for path in tmp_path.iterdir() if path.is_file()
    }
    entries_before = sorted(tmp_path.iterdir())
    reordered = deepcopy(config)
    reordered["sources"].reverse()
    for source in reordered["sources"]:
        source["files"].reverse()

    plan = build_update_plan(config, previous)

    assert build_update_plan(config, previous) == plan
    assert build_update_plan(reordered, previous) == plan
    assert config == config_before
    assert previous == previous_before
    assert sorted(tmp_path.iterdir()) == entries_before
    assert {path: (file_sha256(path), path.stat().st_mtime_ns) for path in files_before} == files_before
    assert not (tmp_path / "tracking").exists()
