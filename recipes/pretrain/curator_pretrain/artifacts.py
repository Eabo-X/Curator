# SPDX-License-Identifier: Apache-2.0
"""Immutable snapshots and per-application attempts on a shared filesystem."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .contracts import (
    LEVELS,
    PROTECTED_COLUMNS,
    ArtifactRef,
    ContractError,
    canonical_json,
    digest,
    file_sha256,
    new_id,
    validate_id,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import BinaryIO

CHANNELS = frozenset({"data", "attributes", "lineage", "decisions", "rejected", "errors"})
RECORD_COLUMN_TYPES = {
    name: pa.string()
    for name in sorted(
        PROTECTED_COLUMNS
        | {
            "text",
            "trace_source_record_id",
            "trace_source_revision",
            "trace_source_locator",
            "source_payload_json",
            "language",
        }
    )
}
RECORD_COLUMN_TYPES["data_types"] = pa.list_(pa.string())


def validate_tracing_columns(table: pa.Table) -> None:
    if not set(table.column_names).issuperset(PROTECTED_COLUMNS):
        msg = "A text result cannot discard protected tracing columns"
        raise ContractError(msg)
    for name in PROTECTED_COLUMNS:
        column = table[name]
        value_type = column.type.value_type if pa.types.is_dictionary(column.type) else column.type
        if (
            not (pa.types.is_string(value_type) or pa.types.is_large_string(value_type))
            or column.null_count
            or pc.any(pc.equal(column, "")).as_py()
        ):
            msg = f"Protected tracing column {name!r} needs nonempty string values"
            raise ContractError(msg)
    if not set(table["level"].to_pylist()) <= LEVELS:
        msg = "Record levels must be L1, L2 or L3"
        raise ContractError(msg)


def table_from_rows(rows: list[dict[str, Any]]) -> pa.Table:
    columns = dict.fromkeys(name for row in rows for name in row) if rows else dict(RECORD_COLUMN_TYPES)
    return pa.table(
        {name: pa.array([row.get(name) for row in rows], type=RECORD_COLUMN_TYPES.get(name)) for name in columns}
    )


def _json_new(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(new_id(".write"))
    try:
        with temporary.open("xb") as stream:
            stream.write(canonical_json(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def capture_code(repository: Path, recipe_dir: Path) -> tuple[dict[str, Any], bytes, dict[str, bytes]]:
    """Capture tracked changes AND new recipe sources; never dump environment secrets."""
    commit = subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()  # noqa: S603,S607
    patch = subprocess.check_output(["git", "-C", str(repository), "diff", "--binary", "HEAD"])  # noqa: S603,S607
    implementation_patch = subprocess.check_output(  # noqa: S603
        ["git", "-C", str(repository), "diff", "--binary", "HEAD", "--", "*.py", "*.toml", "uv.lock"],  # noqa: S607
    )
    sources = {}
    for path in sorted(recipe_dir.rglob("*")):
        if path.is_file() and path.suffix in {".py", ".toml"} and "__pycache__" not in path.parts:
            sources[path.relative_to(repository).as_posix()] = path.read_bytes()
    versions = {}
    for name in (
        "numpy",
        "pyarrow",
        "pydantic",
        "xxhash",
        "marin-dupekit",
        "marin-dupekit-native",
        "nemo-curator",
        "ray",
        "cosmos-xenna",
        "pandas",
        "transformers",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    source_hashes = {name: digest_bytes(data) for name, data in sources.items()}
    native_hashes = {}
    for name in ("dupekit", "dupekit_native"):
        spec = importlib.util.find_spec(name)
        if spec and spec.origin and Path(spec.origin).is_file():
            native_hashes[name] = file_sha256(Path(spec.origin))
    status = subprocess.check_output(  # noqa: S603
        ["git", "-C", str(repository), "status", "--porcelain", "--", str(recipe_dir)],  # noqa: S607
        text=True,
    )
    code = {
        "commit": commit,
        "dirty": bool(patch or status.strip()),
        "patch_sha256": digest_bytes(patch),
        "implementation_patch_sha256": digest_bytes(implementation_patch),
        "source_files": source_hashes,
        "dependencies": versions,
        "native_modules_sha256": native_hashes,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    return code, patch, sources


def code_identity(code: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in code.items() if key not in {"dirty", "patch_sha256"}}


def digest_bytes(value: bytes) -> str:
    import hashlib

    return hashlib.sha256(value).hexdigest()


@dataclass(frozen=True)
class Application:
    pipeline_run_id: str
    application_id: str
    artifact_id: str
    operation: str
    parameters: dict[str, Any]
    inputs: tuple[ArtifactRef, ...]
    recipe_fingerprint: str
    relative_path: str


class Snapshot:
    def __init__(self, store: ArtifactStore, application: Application, attempt_id: str, work: Path):
        self.store = store
        self.application = application
        self.attempt_id = attempt_id
        self.work = work
        self.counts: dict[str, int] = {}
        self._next_parts: dict[str, int] = {}
        self._closed = False

    @contextmanager
    def _partition_output(self, channel: str) -> Iterator[tuple[Path, BinaryIO]]:
        """Allocate shards for this coordinator; concurrent writers are not supported."""
        created_path = None
        try:
            folder = self.work / channel
            folder.mkdir(exist_ok=True)
            part = self._next_parts.get(channel)
            if part is None:
                part = len(list(folder.glob("*.parquet")))
            path = folder / f"part-{part:06d}.parquet"
            with path.open("xb") as writer:
                created_path = path
                yield path, writer
        except BaseException:
            self._next_parts.pop(channel, None)
            if created_path is not None:
                created_path.unlink(missing_ok=True)
            raise
        else:
            self._next_parts[channel] = part + 1

    def write_rows(self, channel: str, rows: list[dict[str, Any]]) -> None:
        if self._closed or channel not in CHANNELS:
            msg = "Cannot write a closed snapshot or an unknown channel"
            raise ContractError(msg)
        table = table_from_rows(rows)
        if channel == "data" and "text" in table.column_names:
            validate_tracing_columns(table)
        with self._partition_output(channel) as (_, writer):
            pq.write_table(table, writer, compression="zstd")
        self.counts[channel] = self.counts.get(channel, 0) + table.num_rows

    def copy_raw(self, source: Path, relative_name: str, expected_sha256: str) -> None:
        if self._closed:
            msg = "Snapshot is closed"
            raise ContractError(msg)
        relative = Path(relative_name)
        if relative.is_absolute() or ".." in relative.parts:
            msg = "Raw file path escapes snapshot"
            raise ContractError(msg)
        target = self.work / "raw" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as reader, target.open("xb") as writer:
            shutil.copyfileobj(reader, writer)
            writer.flush()
            os.fsync(writer.fileno())
        if file_sha256(target) != expected_sha256 or file_sha256(source) != expected_sha256:
            msg = f"Source changed during snapshot: {source}"
            raise ContractError(msg)

    def import_parquet(self, channel: str, source: Path, expected_sha256: str) -> Path:
        if self._closed or channel not in CHANNELS or file_sha256(source) != expected_sha256:
            msg = "Cannot adopt an invalid fragment or write a closed snapshot"
            raise ContractError(msg)
        parquet = pq.ParquetFile(source)
        names = set(parquet.schema_arrow.names)
        if channel == "data":
            if "text" not in names:
                msg = "A text fragment cannot omit its document text"
                raise ContractError(msg)
            columns = sorted(PROTECTED_COLUMNS & names)
            validate_tracing_columns(pa.Table.from_batches([], schema=parquet.schema_arrow).select(columns))
            for batch in parquet.iter_batches(columns=columns, batch_size=1024):
                validate_tracing_columns(pa.Table.from_batches([batch]))
        with self._partition_output(channel) as (target, writer):
            with source.open("rb") as reader:
                shutil.copyfileobj(reader, writer)
                writer.flush()
                os.fsync(writer.fileno())
            if file_sha256(target) != expected_sha256:
                msg = "Fragment changed while copying"
                raise ContractError(msg)
        self.counts[channel] = self.counts.get(channel, 0) + parquet.metadata.num_rows
        return target

    def commit(self, metadata: dict[str, Any]) -> ArtifactRef:
        if self._closed:
            msg = "Snapshot already committed"
            raise ContractError(msg)
        app = self.application
        if not (self.work / "data").exists() and not (self.work / "raw").exists():
            msg = "A snapshot needs a materialized main result, including for empty output"
            raise ContractError(msg)
        inventory = []
        for path in sorted(self.work.rglob("*")):
            if not path.is_file():
                continue
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
            item: dict[str, Any] = {
                "path": path.relative_to(self.work).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
            if path.suffix == ".parquet":
                parquet = pq.ParquetFile(path)
                item["rows"] = parquet.metadata.num_rows
                item["schema"] = str(parquet.schema_arrow)
            inventory.append(item)
        with (self.work / "files.jsonl").open("xb") as stream:
            for item in inventory:
                stream.write(canonical_json(item) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        logical_files = [item for item in inventory if item["path"].startswith(("data/", "raw/"))]
        manifest = {
            "schema_version": "1.0",
            "artifact_id": app.artifact_id,
            "pipeline_run_id": app.pipeline_run_id,
            "application_id": app.application_id,
            "attempt_id": self.attempt_id,
            "status": "completed",
            "operation": {"name": app.operation, "effective_parameters": app.parameters},
            "inputs": [ref.to_dict() for ref in app.inputs],
            "recipe_fingerprint": app.recipe_fingerprint,
            "logical_digest": digest(logical_files),
            "code": self.store.run_info(app.pipeline_run_id)["code"],
            "counts": self.counts,
            "inventory": {"path": "files.jsonl", "sha256": file_sha256(self.work / "files.jsonl")},
            "metadata": metadata,
            "created_at": _now(),
        }
        _json_new(self.work / "manifest.json", manifest)
        _json_new(
            self.work / "_SUCCESS",
            {
                "manifest_sha256": file_sha256(self.work / "manifest.json"),
                "inventory_sha256": file_sha256(self.work / "files.jsonl"),
            },
        )
        destination = self.store.root / app.relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.work.rename(destination)
        except OSError:
            if not (destination / "_SUCCESS").is_file():
                raise
            existing = json.loads((destination / "manifest.json").read_text())
            if (
                existing["application_id"] != app.application_id
                or existing["recipe_fingerprint"] != app.recipe_fingerprint
            ):
                msg = "Conflicting successful artifact"
                raise ContractError(msg) from None
        ref = ArtifactRef(app.artifact_id, app.relative_path, file_sha256(destination / "manifest.json"))
        self.store.verify(ref)
        self.store.register(ref)
        self.store.event(
            app.pipeline_run_id, "application_completed", application_id=app.application_id, artifact=ref.to_dict()
        )
        self._closed = True
        return ref


class ArtifactStore:
    def __init__(self, root: Path | str):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def create_run(
        self, config: dict[str, Any], repository: Path, recipe_dir: Path, *, execution: dict[str, Any] | None = None
    ) -> str:
        run_id = new_id("run")
        folder = self.root / "runs" / run_id
        folder.mkdir(parents=True)
        code, patch, sources = capture_code(repository, recipe_dir)
        _json_new(
            folder / "run.json",
            {
                "pipeline_run_id": run_id,
                "config": config,
                "code": code,
                "execution": execution or {"mode": "cpu_reference"},
                "created_at": _now(),
            },
        )
        (folder / "code.patch").write_bytes(patch)
        for name, payload in sources.items():
            target = folder / "code" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
        (self.root / "checkpoints" / run_id).mkdir(parents=True)
        self.event(run_id, "run_created")
        return run_id

    def run_info(self, run_id: str) -> dict[str, Any]:
        return json.loads((self.root / "runs" / validate_id(run_id) / "run.json").read_text())

    def event(self, run_id: str, event: str, **fields: object) -> None:
        _json_new(
            self.root / "runs" / validate_id(run_id) / "events" / f"{new_id('event')}.json",
            {"time": _now(), "event": event, **fields},
        )

    def new_application(
        self,
        run_id: str,
        operation: str,
        parameters: dict[str, Any],
        inputs: tuple[ArtifactRef, ...] = (),
        source_id: str | None = None,
    ) -> Application:
        input_manifests = [self.verify(ref) for ref in inputs]
        fingerprint = digest(
            {
                "operation": operation,
                "parameters": parameters,
                "input_contents": [m["logical_digest"] for m in input_manifests],
                "code": code_identity(self.run_info(run_id)["code"]),
                "execution": self.run_info(run_id).get("execution"),
            }
        )
        app_id, artifact_id = new_id("apply"), new_id("artifact")
        relative = f"sources/{validate_id(source_id)}/{artifact_id}" if source_id else f"artifacts/{artifact_id}"
        app = Application(run_id, app_id, artifact_id, operation, parameters, inputs, fingerprint, relative)
        _json_new(self.root / "runs" / run_id / "applications" / app_id / "application.json", self._app_dict(app))
        return app

    @staticmethod
    def _app_dict(app: Application) -> dict[str, Any]:
        return {
            **app.__dict__,
            "inputs": [ref.to_dict() for ref in app.inputs],
        }

    def load_application(self, run_id: str, application_id: str) -> Application:
        path = (
            self.root
            / "runs"
            / validate_id(run_id)
            / "applications"
            / validate_id(application_id)
            / "application.json"
        )
        data = json.loads(path.read_text())
        data["inputs"] = tuple(ArtifactRef(**ref) for ref in data["inputs"])
        return Application(**data)

    def start_attempt(self, app: Application) -> Snapshot:
        if (self.root / app.relative_path / "_SUCCESS").exists():
            msg = "Application already succeeded; a deliberate rerun needs a new application"
            raise ContractError(msg)
        for ref in app.inputs:
            self.verify(ref)
        attempt_id = new_id("attempt")
        work = (
            self.root
            / "runs"
            / app.pipeline_run_id
            / "applications"
            / app.application_id
            / "attempts"
            / attempt_id
            / "work"
        )
        work.mkdir(parents=True)
        self.event(app.pipeline_run_id, "attempt_started", application_id=app.application_id, attempt_id=attempt_id)
        return Snapshot(self, app, attempt_id, work)

    def register(self, ref: ArtifactRef) -> None:
        path = self.root / "catalog" / f"{validate_id(ref.artifact_id)}.json"
        try:
            _json_new(path, ref.to_dict())
        except FileExistsError:
            if json.loads(path.read_text()) != ref.to_dict():
                msg = "Catalog identity conflict"
                raise ContractError(msg) from None

    def resolve(self, artifact_id: str) -> ArtifactRef:
        path = self.root / "catalog" / f"{validate_id(artifact_id)}.json"
        ref = ArtifactRef(**json.loads(path.read_text()))
        self.verify(ref)
        return ref

    def verify(self, ref: ArtifactRef) -> dict[str, Any]:  # noqa: C901
        folder = (self.root / ref.relative_path).resolve(strict=True)
        if not folder.is_relative_to(self.root):
            msg = "Artifact reference escapes the tracking root"
            raise ContractError(msg)
        success = json.loads((folder / "_SUCCESS").read_text())
        manifest_sha = file_sha256(folder / "manifest.json")
        if manifest_sha != ref.manifest_sha256 or manifest_sha != success.get("manifest_sha256"):
            msg = "Artifact manifest checksum mismatch"
            raise ContractError(msg)
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["artifact_id"] != ref.artifact_id or manifest["status"] != "completed":
            msg = "Artifact is not a completed result with the requested identity"
            raise ContractError(msg)
        inventory = folder / "files.jsonl"
        if (
            file_sha256(inventory) != success.get("inventory_sha256")
            or file_sha256(inventory) != manifest["inventory"]["sha256"]
        ):
            msg = "File inventory checksum mismatch"
            raise ContractError(msg)
        listed, counts = set(), {}
        for line in inventory.read_text().splitlines():
            item = json.loads(line)
            listed.add(item["path"])
            payload = (folder / item["path"]).resolve(strict=True)
            if (
                not payload.is_relative_to(folder)
                or payload.stat().st_size != item["bytes"]
                or file_sha256(payload) != item["sha256"]
            ):
                msg = f"Artifact payload mismatch: {item['path']}"
                raise ContractError(msg)
            if payload.suffix == ".parquet":
                actual_rows = pq.ParquetFile(payload).metadata.num_rows
                if actual_rows != item.get("rows"):
                    msg = "Parquet row count does not match inventory"
                    raise ContractError(msg)
                channel = Path(item["path"]).parts[0]
                if channel in CHANNELS:
                    counts[channel] = counts.get(channel, 0) + actual_rows
        if counts != manifest["counts"]:
            msg = "Physical table counts do not match the artifact manifest"
            raise ContractError(msg)
        actual = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
        if actual != listed | {"manifest.json", "files.jsonl", "_SUCCESS"}:
            msg = "Artifact contains files outside its sealed inventory"
            raise ContractError(msg)
        return manifest

    def read_rows(self, ref: ArtifactRef, channel: str = "data") -> list[dict[str, Any]]:
        self.verify(ref)
        if channel not in CHANNELS:
            msg = "Unknown channel"
            raise ContractError(msg)
        rows = []
        for path in sorted((self.root / ref.relative_path / channel).glob("*.parquet")):
            rows.extend(pq.read_table(path).to_pylist())
        return rows
