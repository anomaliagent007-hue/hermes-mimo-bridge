"""Hermes MiMo Bridge — production integration between Hermes Agent and Xiaomi MiMo.

Modules:
    client       — OpenAI-compatible MiMo HTTP client with reasoning capture.
    reasoning    — 5-stage long-chain reasoning pipeline.
    orchestrator — Planner / Worker / Critic multi-agent coordinator.
    messagebus   — In-memory async pub/sub for agent-to-agent messaging.
    trace        — Structured JSONL reasoning-trace writer.
    models       — Pydantic schemas for tasks, messages, and traces.
    eval         — Benchmark harness for cross-provider comparison.
"""

from hermes_mimo_bridge.client import MiMoClient, MiMoResponse
from hermes_mimo_bridge.models import AgentMessage, Task, TaskGraph
from hermes_mimo_bridge.orchestrator import MultiAgentOrchestrator
from hermes_mimo_bridge.reasoning import ReasoningPipeline
from hermes_mimo_bridge.trace import TraceWriter

__version__ = "0.1.0"

__all__ = [
    "AgentMessage",
    "MiMoClient",
    "MiMoResponse",
    "MultiAgentOrchestrator",
    "ReasoningPipeline",
    "Task",
    "TaskGraph",
    "TraceWriter",
]
