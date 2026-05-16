"""In-memory async pub/sub for inter-agent messaging.

A simple topic-based message bus — Workers and Critic subscribe to topics,
the Planner publishes Tasks, results flow back through the same bus.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import AsyncIterator

from hermes_mimo_bridge.models import AgentMessage


class MessageBus:
    """Topic-based async message bus.

    Each topic gets its own asyncio.Queue. Multiple subscribers on the same
    topic receive copies of every message (fan-out).
    """

    def __init__(self) -> None:
        self._topics: dict[str, list[asyncio.Queue[AgentMessage]]] = defaultdict(list)
        self._closed = False

    async def publish(self, message: AgentMessage) -> None:
        if self._closed:
            raise RuntimeError("MessageBus is closed")
        for queue in self._topics[message.topic]:
            await queue.put(message)

    def subscribe(self, topic: str) -> asyncio.Queue[AgentMessage]:
        queue: asyncio.Queue[AgentMessage] = asyncio.Queue()
        self._topics[topic].append(queue)
        return queue

    async def stream(self, topic: str) -> AsyncIterator[AgentMessage]:
        queue = self.subscribe(topic)
        while not self._closed:
            msg = await queue.get()
            yield msg

    def close(self) -> None:
        self._closed = True
        for queues in self._topics.values():
            for queue in queues:
                # Drain any pending consumers
                while not queue.empty():
                    try:
                        queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
