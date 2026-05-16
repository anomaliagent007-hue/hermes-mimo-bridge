"""Tests for the JSONL TraceWriter."""

from __future__ import annotations

from pathlib import Path

from hermes_mimo_bridge.trace import TraceWriter


def test_trace_writer_appends_jsonl(tmp_path: Path) -> None:
    writer = TraceWriter(run_id="run-1", trace_dir=str(tmp_path))
    writer.write(agent="planner", stage="decompose", reasoning="thinking", output="result")
    writer.write(agent="worker-1", stage="execute", output="42")

    entries = writer.read()
    assert len(entries) == 2
    assert entries[0].agent == "planner"
    assert entries[0].stage == "decompose"
    assert entries[0].reasoning == "thinking"
    assert entries[1].agent == "worker-1"
    assert entries[1].output == "42"


def test_trace_writer_creates_parent_directory(tmp_path: Path) -> None:
    nested = tmp_path / "nested" / "deeper"
    writer = TraceWriter(run_id="run-2", trace_dir=str(nested))
    writer.write(agent="x", stage="y")
    assert writer.path.exists()
    assert writer.path.parent == nested
