"""Pydantic data models — tasks, messages, reasoning traces."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return uuid4().hex[:12]


class TaskStatus(str, Enum):
    PENDING = "pending"
    DISPATCHED = "dispatched"
    DONE = "done"
    REJECTED = "rejected"
    FAILED = "failed"


class Task(BaseModel):
    """A single subtask in a TaskGraph."""

    id: str = Field(default_factory=_new_id)
    description: str
    depends_on: list[str] = Field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    result: str | None = None
    reasoning: str | None = None
    attempts: int = 0


class TaskGraph(BaseModel):
    """A DAG of tasks produced by the Planner agent."""

    goal: str
    tasks: list[Task] = Field(default_factory=list)

    def ready(self) -> list[Task]:
        """Return all PENDING tasks whose dependencies are DONE."""
        done_ids = {t.id for t in self.tasks if t.status == TaskStatus.DONE}
        return [
            t
            for t in self.tasks
            if t.status == TaskStatus.PENDING and all(d in done_ids for d in t.depends_on)
        ]

    def by_id(self, task_id: str) -> Task | None:
        return next((t for t in self.tasks if t.id == task_id), None)

    def is_complete(self) -> bool:
        return all(t.status in (TaskStatus.DONE, TaskStatus.FAILED) for t in self.tasks)


class AgentMessage(BaseModel):
    """A message on the inter-agent message bus."""

    id: str = Field(default_factory=_new_id)
    ts: str = Field(default_factory=_now_iso)
    sender: str
    recipient: str
    topic: str
    payload: dict[str, Any] = Field(default_factory=dict)


class TraceEntry(BaseModel):
    """A single line in a reasoning trace JSONL file."""

    ts: str = Field(default_factory=_now_iso)
    agent: str
    stage: str
    reasoning: str = ""
    output: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
