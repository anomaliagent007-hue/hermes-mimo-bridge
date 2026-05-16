"""Structured JSONL writer for reasoning traces."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

from hermes_mimo_bridge.models import TraceEntry


class TraceWriter:
    """Append-only JSONL writer for reasoning traces.

    Thread-safe — multiple worker agents can call ``write()`` concurrently.
    """

    def __init__(self, run_id: str, trace_dir: str | os.PathLike[str] | None = None) -> None:
        base = Path(trace_dir or os.environ.get("TRACE_DIR", "./traces"))
        base.mkdir(parents=True, exist_ok=True)
        self.path = base / f"{run_id}.jsonl"
        self._lock = threading.Lock()

    def write(
        self,
        agent: str,
        stage: str,
        reasoning: str = "",
        output: str = "",
        **metadata: Any,
    ) -> None:
        entry = TraceEntry(
            agent=agent,
            stage=stage,
            reasoning=reasoning,
            output=output,
            metadata=metadata,
        )
        line = entry.model_dump_json()
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def read(self) -> list[TraceEntry]:
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8") as f:
            return [TraceEntry.model_validate(json.loads(line)) for line in f if line.strip()]
