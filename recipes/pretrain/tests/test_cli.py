# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: S101, PLR2004
"""Source update planning is available without starting a runtime or artifact run."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from curator_pretrain.cli import main

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_plan_update_round_trip_leaves_tracking_store_uncreated(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    raw = tmp_path / "raw.jsonl"
    raw.write_text('{"text":"original document"}\n')
    tracking = tmp_path / "tracking"
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "tracking_root": str(tracking),
                "sources": [{"source_id": "web", "revision": "v1", "files": [str(raw)]}],
            }
        )
    )
    assert main(["plan-update", "--config", str(config)]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["summary"]["new"] == 1
    previous = tmp_path / "previous.json"
    previous.write_text(json.dumps(first))

    assert main(["plan-update", "--config", str(config), "--previous-plan", str(previous)]) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["summary"]["unchanged"] == 1
    assert second["execution_status"] == "not_started"
    assert not tracking.exists()
    assert raw.read_text() == '{"text":"original document"}\n'


def test_plan_update_reports_invalid_previous_json(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    previous = tmp_path / "bad.json"
    previous.write_text("not a plan")
    assert main(["plan-update", "--config", str(tmp_path / "unused.json"), "--previous-plan", str(previous)]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "JSONDecodeError" in captured.err
