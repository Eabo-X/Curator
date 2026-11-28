# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: S101, PLR2004
"""Import real files and sealed references using explicit protocol-only CPT fixtures."""

from __future__ import annotations

import fcntl
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from curator_pretrain import artifacts, pool_import
from curator_pretrain.artifacts import ArtifactStore, Snapshot
from curator_pretrain.cli import main
from curator_pretrain.contracts import ArtifactRef, ContractError, digest, file_sha256
from curator_pretrain.pool_import import candidate_digest, import_pool, load_import_manifest
from curator_pretrain.workflow_artifacts import verify_pool


def _write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _file(path: Path) -> dict[str, str]:
    return {"path": path.name, "sha256": file_sha256(path)}


def _bundle(tmp_path: Path, record_changes: dict[str, Any] | None = None) -> dict[str, Path]:
    folder = tmp_path / "external"
    folder.mkdir(parents=True)
    paths = {
        name: folder / f"{name}.json"
        for name in ("manifest", "evaluation", "decision", "decontamination", "eval_manifest")
    }
    paths.update(root=tmp_path / "store", document=folder / "candidate.parquet")
    benchmark = folder / "benchmark.jsonl"
    benchmark.write_text('{"text":"held-out fixture"}\n', encoding="utf-8")
    _write(
        paths["eval_manifest"],
        {
            "status": "sealed",
            "eval_suite_id": "protocol-only",
            "revision": "v1",
            "files": [{**_file(benchmark), "revision": "v1", "extraction_policy_version": "v1"}],
        },
    )
    record = {
        "trace_record_id": "record-1",
        "trace_source_snapshot_id": "external-snapshot-v1",
        "trace_source_id": "external-source",
        "trace_source_revision": "v1",
        "trace_content_hash": "content-hash-1",
        "level": "L2",
        "language": "en",
        "text": "External document retained without rewriting.",
        **(record_changes or {}),
    }
    pq.write_table(pa.Table.from_pylist([record]), paths["document"])
    identity = candidate_digest(
        "external-source",
        "v1",
        [
            {
                "sha256": file_sha256(paths["document"]),
                "bytes": paths["document"].stat().st_size,
            }
        ],
    )
    binding = {
        "schema_version": "1.0",
        "candidate_digest": identity,
        "eval_manifest_sha256": file_sha256(paths["eval_manifest"]),
    }
    _write(paths["decontamination"], {**binding, "status": "completed", "policy_version": "fixture-policy-v1"})
    experiment = {
        "base_checkpoint": {"id": "protocol-only-checkpoint", "revision": "v1"},
        "tokenizer": {"id": "protocol-only-tokenizer", "revision": "v1"},
        "effective_token_budget": 128,
        "seed": 42,
        "training_parameters": {"sequence_length": 32},
    }
    _write(
        paths["evaluation"],
        {
            **binding,
            "status": "completed",
            "experiment_id": "external-protocol-fixture",
            "experiment": experiment,
            "control_fingerprint": digest(experiment),
            "effective_tokens": {"baseline": 128, "candidate": 128},
            "metrics": {"held_out_loss_delta": -0.01},
            "test_fixture_only": True,
        },
    )
    _write(
        paths["decision"],
        {
            **binding,
            "report_sha256": file_sha256(paths["evaluation"]),
            "decision": "approved",
            "decision_policy_version": "fixture-admission-v1",
        },
    )
    _write(
        paths["manifest"],
        {
            "schema_version": "1.0",
            "eval_manifest": paths["eval_manifest"].name,
            "candidates": [
                {
                    "source_id": "external-source",
                    "revision": "v1",
                    "documents": {"files": [_file(paths["document"])]},
                    **{name: _file(paths[name]) for name in ("decontamination", "evaluation", "decision")},
                }
            ],
        },
    )
    return paths


def _rewrite(paths: dict[str, Path], name: str, changes: dict[str, Any]) -> None:
    payload = json.loads(paths[name].read_text())
    payload.update(changes)
    _write(paths[name], payload)
    manifest = json.loads(paths["manifest"].read_text())
    manifest["candidates"][0][name] = _file(paths[name])
    if name == "evaluation":
        decision = json.loads(paths["decision"].read_text())
        decision["report_sha256"] = file_sha256(paths[name])
        _write(paths["decision"], decision)
        manifest["candidates"][0]["decision"] = _file(paths["decision"])
    _write(paths["manifest"], manifest)


def _replace_shards(paths: dict[str, Path], tables: list[pa.Table], *, source_id: str = "external-source") -> None:
    manifest = json.loads(paths["manifest"].read_text())
    candidate = manifest["candidates"][0]
    candidate["source_id"] = source_id
    files = []
    for index, table in enumerate(tables):
        shard = paths["document"].with_name(f"candidate-{index:06d}.parquet")
        pq.write_table(table, shard)
        files.append(_file(shard))
    candidate["documents"] = {"files": files}
    identity = candidate_digest(
        source_id,
        candidate["revision"],
        [{**entry, "bytes": (paths["manifest"].parent / entry["path"]).stat().st_size} for entry in files],
    )
    for name in ("decontamination", "evaluation", "decision"):
        payload = json.loads(paths[name].read_text())
        payload["candidate_digest"] = identity
        if name == "decision":
            payload["report_sha256"] = file_sha256(paths["evaluation"])
        _write(paths[name], payload)
        candidate[name] = _file(paths[name])
    _write(paths["manifest"], manifest)


def _absolute_candidate(paths: dict[str, Path]) -> dict[str, Any]:
    candidate = json.loads(paths["manifest"].read_text())["candidates"][0]
    for item in candidate["documents"]["files"]:
        item["path"] = str(paths["manifest"].parent / item["path"])
    for name in ("decontamination", "evaluation", "decision"):
        candidate[name]["path"] = str(paths[name])
    return candidate


def _references(paths: dict[str, Path], result: dict[str, Any]) -> tuple[ArtifactRef, ArtifactRef, ArtifactRef]:
    store = ArtifactStore(paths["root"])
    pool = verify_pool(store, ArtifactRef(**result["input_pool"]))
    document, decision = ArtifactRef(**pool["documents"][0]), ArtifactRef(**pool["decisions"][0])
    approved = store.verify(decision)
    report = next(
        ArtifactRef(**item)
        for item in approved["inputs"]
        if item["artifact_id"] == approved["metadata"]["report_artifact_id"]
    )
    return document, report, decision


def _reference_manifest(paths: dict[str, Path], result: dict[str, Any]) -> Path:
    document, report, decision = _references(paths, result)
    path = paths["manifest"].with_name("references.json")
    _write(
        path,
        {
            "schema_version": "1.0",
            "eval_manifest": paths["eval_manifest"].name,
            "candidates": [
                {
                    "source_id": "external-source",
                    "revision": "v1",
                    "documents": {"artifact_ref": document.to_dict()},
                    "evaluation": {"artifact_ref": report.to_dict()},
                    "decision": {"artifact_ref": decision.to_dict()},
                }
            ],
        },
    )
    return path


def test_import_preserves_shards_original_reports_and_sealed_provenance(tmp_path: Path) -> None:
    paths = _bundle(tmp_path)
    result = import_pool(paths["root"], paths["manifest"])
    assert result["status"] == "pool_imported"
    assert result["execution_mode"] == "external_pool_import"
    assert result["experiments_executed"] is False
    store = ArtifactStore(paths["root"])
    document, report, decision = _references(paths, result)
    adopted = next((store.root / document.relative_path / "data").glob("*.parquet"))
    assert adopted.read_bytes() == paths["document"].read_bytes()
    assert (store.root / report.relative_path / "raw/external-evaluation.json").read_bytes() == paths[
        "evaluation"
    ].read_bytes()
    assert (store.root / decision.relative_path / "raw/external-decision.json").read_bytes() == paths[
        "decision"
    ].read_bytes()
    metadata = store.verify(document)["metadata"]
    assert metadata["source_revision"] == "v1"
    assert metadata["evidence_origin"] == "external"
    assert metadata["eligible_for_training"] is False
    assert verify_pool(store, ArtifactRef(**result["input_pool"]))["eligible_for_training"] is True


def test_repeat_and_explicit_resume_reuse_exact_artifacts(tmp_path: Path) -> None:
    paths = _bundle(tmp_path)
    first = import_pool(paths["root"], paths["manifest"])
    applications = sorted(paths["root"].glob("runs/*/applications/*/application.json"))
    assert import_pool(paths["root"], paths["manifest"]) == first
    assert import_pool(paths["root"], paths["manifest"], first["pipeline_run_id"]) == first
    assert sorted(paths["root"].glob("runs/*/applications/*/application.json")) == applications


def test_import_preserves_dictionary_encoded_text(tmp_path: Path) -> None:
    paths = _bundle(tmp_path)
    table = pq.read_table(paths["document"])
    _replace_shards(
        paths, [table.set_column(table.schema.get_field_index("text"), "text", table["text"].dictionary_encode())]
    )
    result = import_pool(paths["root"], paths["manifest"])
    document, _, _ = _references(paths, result)
    shard = next((paths["root"] / document.relative_path / "data").glob("*.parquet"))
    assert pa.types.is_dictionary(pq.read_schema(shard).field("text").type)


def test_import_receipt_lock_only_blocks_the_same_inputs(tmp_path: Path) -> None:
    paths = _bundle(tmp_path)
    import_pool(paths["root"], paths["manifest"])
    receipt = next((paths["root"] / "imports").glob("*.json"))
    other = _bundle(tmp_path / "other")
    with receipt.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ContractError, match="these exact inputs and code is active"):
            import_pool(paths["root"], paths["manifest"])
        assert import_pool(paths["root"], other["manifest"])["status"] == "pool_imported"


def test_new_code_uses_new_receipt_but_explicit_resume_remains_strict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _bundle(tmp_path)
    first = import_pool(paths["root"], paths["manifest"])
    original = artifacts.capture_code

    def upgraded(repository: Path, recipe_dir: Path) -> tuple[dict[str, Any], bytes, dict[str, bytes]]:
        code, patch, sources = original(repository, recipe_dir)
        return {**code, "importer_test_revision": "next-version"}, patch, sources

    monkeypatch.setattr(artifacts, "capture_code", upgraded)
    monkeypatch.setattr(pool_import, "capture_code", upgraded)
    updated = import_pool(paths["root"], paths["manifest"])
    assert updated["pipeline_run_id"] != first["pipeline_run_id"]
    assert len(list((paths["root"] / "imports").glob("*.json"))) == 2
    with pytest.raises(ContractError, match="unchanged evidence, configuration and code"):
        import_pool(paths["root"], paths["manifest"], first["pipeline_run_id"])


def test_failed_import_resumes_completed_nodes_without_new_document_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _bundle(tmp_path)
    original = Snapshot.copy_raw

    def fail_decision(self: Snapshot, source: Path, relative_name: str, expected_sha256: str) -> None:
        if relative_name == "external-decision.json":
            message = "temporary fixture interruption"
            raise OSError(message)
        original(self, source, relative_name, expected_sha256)

    monkeypatch.setattr(Snapshot, "copy_raw", fail_decision)
    with pytest.raises(ContractError, match="resume run"):
        import_pool(paths["root"], paths["manifest"])
    saved = {path.parent.name for path in paths["root"].glob("artifacts/*/_SUCCESS")}
    monkeypatch.setattr(Snapshot, "copy_raw", original)
    result = import_pool(paths["root"], paths["manifest"])
    assert saved <= {path.parent.name for path in paths["root"].glob("artifacts/*/_SUCCESS")}
    assert result["documents"][0]["artifact_id"] in saved
    assert len(list(paths["root"].glob("runs/*/run.json"))) == 1


def test_existing_refs_and_previous_pool_retain_document_identity(tmp_path: Path) -> None:
    paths = _bundle(tmp_path)
    first = import_pool(paths["root"], paths["manifest"])
    manifest = _reference_manifest(paths, first)
    value = json.loads(manifest.read_text())
    value["previous_pool"] = first["input_pool"]
    _write(manifest, value)
    result = import_pool(paths["root"], manifest)
    pool = verify_pool(ArtifactStore(paths["root"]), ArtifactRef(**result["input_pool"]))
    assert pool["documents"] == first["documents"]
    assert pool["previous_pool"] == first["input_pool"]


def test_previous_pool_rejects_duplicate_physical_copy_of_same_source_revision(tmp_path: Path) -> None:
    paths = _bundle(tmp_path)
    first = import_pool(paths["root"], paths["manifest"])
    value = json.loads(paths["manifest"].read_text())
    value["previous_pool"] = first["input_pool"]
    _write(paths["manifest"], value)
    with pytest.raises(ContractError, match="already contains this source revision"):
        import_pool(paths["root"], paths["manifest"])
    assert len(list(paths["root"].glob("artifacts/*/raw/pool.json"))) == 1


@pytest.mark.parametrize("placement", ["same_shard", "different_shards", "different_batches"])
def test_record_id_collision_within_candidate_blocks_pool_publication(tmp_path: Path, placement: str) -> None:
    paths = _bundle(tmp_path)
    table = pq.read_table(paths["document"])
    if placement == "different_shards":
        tables = [table, table]
    elif placement == "different_batches":
        row = table.to_pylist()[0]
        rows = [{**row, "trace_record_id": f"record-{index}"} for index in range(1025)]
        rows[-1]["trace_record_id"] = rows[0]["trace_record_id"]
        tables = [pa.Table.from_pylist(rows)]
    else:
        tables = [pa.concat_tables([table, table])]
    _replace_shards(paths, tables)
    with pytest.raises(ContractError, match="unique across all input shards"):
        import_pool(paths["root"], paths["manifest"])
    assert not list(paths["root"].glob("artifacts/*/raw/pool.json"))


@pytest.mark.parametrize("historical", [False, True])
def test_record_id_collision_across_new_sources_or_previous_pool_blocks_publication(
    tmp_path: Path, historical: bool
) -> None:
    first = _bundle(tmp_path)
    other = _bundle(tmp_path / "other", {"trace_source_id": "another-source"})
    _replace_shards(other, [pq.read_table(other["document"])], source_id="another-source")
    manifest = json.loads(other["manifest"].read_text())
    if historical:
        admitted = import_pool(first["root"], first["manifest"])
        manifest["previous_pool"] = admitted["input_pool"]
    else:
        manifest["candidates"].append(_absolute_candidate(first))
    _write(other["manifest"], manifest)
    with pytest.raises(ContractError, match="unique across all input shards"):
        import_pool(first["root"], other["manifest"])
    assert len(list(first["root"].glob("artifacts/*/raw/pool.json"))) == int(historical)


def test_identity_validation_is_reused_after_pool_publication_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from curator_pretrain.workflow_partition import RecordIdentityIndex

    paths = _bundle(tmp_path)
    original = pool_import.publish_pool

    def fail_publish(*_args: object, **_kwargs: object) -> dict[str, Any]:
        message = "temporary pool publication interruption"
        raise OSError(message)

    monkeypatch.setattr(pool_import, "publish_pool", fail_publish)
    with pytest.raises(ContractError, match="publication interruption"):
        import_pool(paths["root"], paths["manifest"])
    proof = next(paths["root"].glob("artifacts/*/raw/record_identity_validation.json"))
    assert json.loads(proof.read_text())["records"] == 1
    monkeypatch.setattr(pool_import, "publish_pool", original)

    def no_repeat_scan(_self: RecordIdentityIndex, _batch: pa.RecordBatch) -> list[str]:
        pytest.fail("A sealed identity validation must not rebuild the full record index on resume")

    monkeypatch.setattr(RecordIdentityIndex, "add", no_repeat_scan)
    result = import_pool(paths["root"], paths["manifest"])
    pool = ArtifactStore(paths["root"]).verify(ArtifactRef(**result["input_pool"]))
    assert proof.parent.parent.name in {ref["artifact_id"] for ref in pool["inputs"]}


@pytest.mark.parametrize(
    ("name", "changes", "message"),
    [
        ("evaluation", {"candidate_digest": "wrong"}, "candidate bytes"),
        ("evaluation", {"eval_manifest_sha256": "wrong"}, "evaluation version"),
        ("evaluation", {"status": "pending"}, "completed external"),
        ("evaluation", {"effective_tokens": {"baseline": 128, "candidate": 127}}, "effective token budgets"),
        ("evaluation", {"control_fingerprint": "wrong"}, "fingerprint"),
        ("evaluation", {"metrics": {}}, "finite metrics"),
        ("decision", {"decision": "needs_repeat"}, "existing approved"),
        ("decision", {"report_sha256": "wrong"}, "supplied CPT report"),
        ("decontamination", {"status": "pending"}, "must be completed"),
    ],
)
def test_invalid_external_evidence_rejected_before_store_creation(
    tmp_path: Path, name: str, changes: dict[str, Any], message: str
) -> None:
    paths = _bundle(tmp_path)
    _rewrite(paths, name, changes)
    with pytest.raises(ContractError, match=message):
        import_pool(paths["root"], paths["manifest"])
    assert not paths["root"].exists()


@pytest.mark.parametrize("column", ["trace_source_id", "trace_source_revision"])
def test_shard_source_and_revision_cannot_be_relabelled(tmp_path: Path, column: str) -> None:
    paths = _bundle(tmp_path, {column: "another-source-or-version"})
    with pytest.raises(ContractError, match="Imported documents contain a different"):
        import_pool(paths["root"], paths["manifest"])
    assert not list(paths["root"].glob("artifacts/*/raw/pool.json"))


def test_existing_reference_revision_cannot_be_relabelled(tmp_path: Path) -> None:
    paths = _bundle(tmp_path)
    first = import_pool(paths["root"], paths["manifest"])
    manifest = _reference_manifest(paths, first)
    value = json.loads(manifest.read_text())
    value["candidates"][0]["revision"] = "v2"
    _write(manifest, value)
    with pytest.raises(ContractError, match="sealed source and revision"):
        import_pool(paths["root"], manifest)


def test_existing_decision_must_bind_supplied_report_not_any_valid_report(tmp_path: Path) -> None:
    paths = _bundle(tmp_path)
    first = import_pool(paths["root"], paths["manifest"])
    manifest = _reference_manifest(paths, first)
    document, report, _ = _references(paths, first)
    store = ArtifactStore(paths["root"])
    snapshot = store.start_attempt(store.new_application(first["pipeline_run_id"], "another_report", {}, (document,)))
    snapshot.copy_raw(paths["evaluation"], "report.json", file_sha256(paths["evaluation"]))
    another = snapshot.commit(store.verify(report)["metadata"])
    value = json.loads(manifest.read_text())
    value["candidates"][0]["evaluation"] = {"artifact_ref": another.to_dict()}
    _write(manifest, value)
    with pytest.raises(ContractError, match="exact supplied candidate and report"):
        import_pool(paths["root"], manifest)


def test_declared_optional_evidence_is_verified_and_preserved(tmp_path: Path) -> None:
    paths = _bundle(tmp_path)
    log = paths["manifest"].with_name("training.log")
    log.write_text("protocol-only completed external log\n", encoding="utf-8")
    _rewrite(paths, "evaluation", {"evidence_files": [_file(log)]})
    result = import_pool(paths["root"], paths["manifest"])
    _, report, _ = _references(paths, result)
    sealed = paths["root"] / report.relative_path / "raw/evidence/000000-training.log"
    assert sealed.read_bytes() == log.read_bytes()
    log.write_text("changed", encoding="utf-8")
    with pytest.raises(ContractError, match="checksum mismatch"):
        load_import_manifest(paths["manifest"])


def test_json_change_between_hashing_and_reading_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = _bundle(tmp_path)
    original = Path.read_bytes

    def changed(path: Path) -> bytes:
        result = original(path)
        return result + b" " if path == paths["evaluation"] else result

    monkeypatch.setattr(Path, "read_bytes", changed)
    with pytest.raises(ContractError, match="before JSON parsing"):
        load_import_manifest(paths["manifest"])
    assert not paths["root"].exists()


def test_cli_returns_downstream_input_pool_reference(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    paths = _bundle(tmp_path)
    args = ["import-pool", "--root", str(paths["root"]), "--manifest", str(paths["manifest"])]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    verify_pool(ArtifactStore(paths["root"]), ArtifactRef(**result["input_pool"]))
    paths["document"].write_bytes(b"changed")
    assert main(args) == 2
    assert "checksum mismatch" in capsys.readouterr().err
