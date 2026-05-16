"""Tests for hermes_mimo_bridge.models — pure data structures, no network."""

from __future__ import annotations

from hermes_mimo_bridge.models import Task, TaskGraph, TaskStatus


def test_task_default_status_is_pending() -> None:
    t = Task(description="anything")
    assert t.status == TaskStatus.PENDING
    assert t.attempts == 0
    assert t.result is None


def test_taskgraph_ready_returns_only_unblocked_tasks() -> None:
    t1 = Task(id="t1", description="root")
    t2 = Task(id="t2", description="depends on t1", depends_on=["t1"])
    t3 = Task(id="t3", description="independent")
    graph = TaskGraph(goal="test", tasks=[t1, t2, t3])

    ready = graph.ready()
    ready_ids = {t.id for t in ready}
    assert ready_ids == {"t1", "t3"}

    t1.status = TaskStatus.DONE
    ready_after = graph.ready()
    ready_after_ids = {t.id for t in ready_after}
    assert "t2" in ready_after_ids


def test_taskgraph_is_complete_when_all_terminal() -> None:
    t1 = Task(id="t1", description="a", status=TaskStatus.DONE)
    t2 = Task(id="t2", description="b", status=TaskStatus.FAILED)
    graph = TaskGraph(goal="test", tasks=[t1, t2])
    assert graph.is_complete() is True


def test_taskgraph_by_id_finds_or_returns_none() -> None:
    t1 = Task(id="abc", description="x")
    graph = TaskGraph(goal="test", tasks=[t1])
    assert graph.by_id("abc") is t1
    assert graph.by_id("missing") is None
