"""Tests for the in-memory MessageBus."""

from __future__ import annotations

import asyncio

import pytest

from hermes_mimo_bridge.messagebus import MessageBus
from hermes_mimo_bridge.models import AgentMessage


@pytest.mark.asyncio
async def test_message_bus_fanout_to_multiple_subscribers() -> None:
    bus = MessageBus()
    sub1 = bus.subscribe("task.done")
    sub2 = bus.subscribe("task.done")

    msg = AgentMessage(sender="planner", recipient="all", topic="task.done", payload={"ok": True})
    await bus.publish(msg)

    received1 = await asyncio.wait_for(sub1.get(), timeout=1.0)
    received2 = await asyncio.wait_for(sub2.get(), timeout=1.0)

    assert received1.id == msg.id
    assert received2.id == msg.id
    assert received1.payload == {"ok": True}


@pytest.mark.asyncio
async def test_message_bus_publish_after_close_raises() -> None:
    bus = MessageBus()
    bus.close()

    with pytest.raises(RuntimeError, match="closed"):
        await bus.publish(
            AgentMessage(sender="x", recipient="y", topic="t", payload={})
        )


@pytest.mark.asyncio
async def test_message_bus_isolates_topics() -> None:
    bus = MessageBus()
    sub_a = bus.subscribe("topic.a")
    sub_b = bus.subscribe("topic.b")

    await bus.publish(
        AgentMessage(sender="x", recipient="y", topic="topic.a", payload={"x": 1})
    )

    assert not sub_b.qsize()
    msg = await asyncio.wait_for(sub_a.get(), timeout=1.0)
    assert msg.payload == {"x": 1}
