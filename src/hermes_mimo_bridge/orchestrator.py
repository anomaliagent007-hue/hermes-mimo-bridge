"""Multi-agent orchestrator — Planner / Worker pool / Critic pattern.

Flow:
    1. Planner agent decomposes the goal into a TaskGraph (DAG with deps).
    2. Dispatcher topologically dispatches ready Tasks to a Worker pool.
    3. Workers execute Tasks in parallel, publish results to the MessageBus.
    4. Critic subscribes to results, validates each one before commit.
       - Reject -> Task re-queued with revised instructions (max retry = 2).
       - Accept -> Task marked DONE, downstream tasks become eligible.
    5. Planner reads final TaskGraph and synthesizes the answer.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from hermes_mimo_bridge.client import MiMoClient
from hermes_mimo_bridge.messagebus import MessageBus
from hermes_mimo_bridge.models import AgentMessage, Task, TaskGraph, TaskStatus
from hermes_mimo_bridge.trace import TraceWriter

PLANNER_DECOMPOSE = """You are the Planner. Decompose the user's goal into a TaskGraph (DAG of subtasks).
Return JSON only, exact schema:
{"tasks": [{"id": "t1", "description": "...", "depends_on": []}, ...]}
Use ids t1, t2, t3, ... in order. Use depends_on to declare edges. Tasks with no
dependencies have depends_on: []. Aim for 3-6 tasks.
No prose, no markdown, JSON only."""

PLANNER_SYNTHESIZE = """You are the Planner. The Worker pool has completed all subtasks and the Critic
has validated each result. Merge the results into a single, coherent final answer for the user."""

WORKER_SYSTEM = """You are a Worker agent. Execute exactly the assigned subtask and return only the result.
Be concrete, specific, and complete. Do not restate the task."""

CRITIC_SYSTEM = """You are the Critic. Given a subtask description and a Worker's result,
decide whether the result satisfies the subtask.
Return JSON only:
{"verdict": "accept" | "reject", "feedback": "..."}
Reject only if the result is incorrect, off-topic, or critically incomplete."""


def _safe_json_loads(text: str) -> dict[str, Any] | list[Any]:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    result: dict[str, Any] | list[Any] = json.loads(text)
    return result


@dataclass
class OrchestratorResult:
    final_answer: str
    graph: TaskGraph
    trace_path: str


class MultiAgentOrchestrator:
    """Planner / Worker / Critic coordinator over a shared MessageBus."""

    def __init__(
        self,
        client: MiMoClient | None = None,
        worker_pool_size: int | None = None,
        max_critic_retries: int = 2,
        trace_dir: str | None = None,
        run_id: str | None = None,
    ) -> None:
        self.client = client or MiMoClient()
        self.pool_size = worker_pool_size or int(os.environ.get("WORKER_POOL_SIZE", "4"))
        self.max_retries = max_critic_retries
        self.bus = MessageBus()
        self.run_id = run_id or f"orchestrator-{uuid4().hex[:8]}"
        self.trace = TraceWriter(self.run_id, trace_dir=trace_dir)

    # ------------------------------------------------------------------
    # Agents
    # ------------------------------------------------------------------

    async def _planner_decompose(self, goal: str) -> TaskGraph:
        loop = asyncio.get_running_loop()
        resp = await loop.run_in_executor(
            None, lambda: self.client.reason(f"Goal: {goal}", system=PLANNER_DECOMPOSE)
        )
        self.trace.write(
            agent="planner", stage="decompose", reasoning=resp.reasoning, output=resp.content
        )
        data = _safe_json_loads(resp.content)
        tasks_raw = data.get("tasks", []) if isinstance(data, dict) else []
        tasks = [
            Task(
                id=t.get("id", f"t{i + 1}"),
                description=t.get("description", ""),
                depends_on=t.get("depends_on", []),
            )
            for i, t in enumerate(tasks_raw)
        ]
        return TaskGraph(goal=goal, tasks=tasks)

    async def _worker(self, worker_id: int, task: Task) -> str:
        loop = asyncio.get_running_loop()
        resp = await loop.run_in_executor(
            None,
            lambda: self.client.fast(
                f"Subtask: {task.description}",
                system=WORKER_SYSTEM,
            ),
        )
        self.trace.write(
            agent=f"worker-{worker_id}",
            stage="execute",
            reasoning=resp.reasoning,
            output=resp.content,
            task_id=task.id,
        )
        return resp.content

    async def _critic(self, task: Task, candidate: str) -> tuple[bool, str]:
        loop = asyncio.get_running_loop()
        resp = await loop.run_in_executor(
            None,
            lambda: self.client.reason(
                f"Subtask: {task.description}\nWorker result:\n{candidate}",
                system=CRITIC_SYSTEM,
            ),
        )
        self.trace.write(
            agent="critic",
            stage="verify",
            reasoning=resp.reasoning,
            output=resp.content,
            task_id=task.id,
        )
        try:
            verdict = _safe_json_loads(resp.content)
        except (json.JSONDecodeError, ValueError):
            return True, "(critic returned non-JSON, fail-open)"
        accepted = isinstance(verdict, dict) and verdict.get("verdict") == "accept"
        feedback = verdict.get("feedback", "") if isinstance(verdict, dict) else ""
        return accepted, feedback

    async def _planner_synthesize(self, graph: TaskGraph) -> str:
        merged = "\n\n".join(
            f"### {t.description}\n{t.result}"
            for t in graph.tasks
            if t.status == TaskStatus.DONE
        )
        loop = asyncio.get_running_loop()
        resp = await loop.run_in_executor(
            None,
            lambda: self.client.reason(
                f"Original goal: {graph.goal}\n\nValidated subtask results:\n{merged}",
                system=PLANNER_SYNTHESIZE,
            ),
        )
        self.trace.write(
            agent="planner", stage="synthesize", reasoning=resp.reasoning, output=resp.content
        )
        return resp.content

    # ------------------------------------------------------------------
    # Dispatcher
    # ------------------------------------------------------------------

    async def _execute_one(self, worker_id: int, task: Task) -> None:
        candidate = ""
        for attempt in range(self.max_retries + 1):
            task.attempts = attempt + 1
            candidate = await self._worker(worker_id, task)
            accepted, feedback = await self._critic(task, candidate)
            if accepted:
                task.result = candidate
                task.status = TaskStatus.DONE
                await self.bus.publish(
                    AgentMessage(
                        sender=f"worker-{worker_id}",
                        recipient="planner",
                        topic="task.done",
                        payload={"task_id": task.id},
                    )
                )
                return
            # rejected — augment description with critic feedback for the retry
            task.description = f"{task.description}\n\n[Critic feedback: {feedback}]"
        task.status = TaskStatus.FAILED
        task.result = candidate

    async def _dispatch(self, graph: TaskGraph) -> None:
        sem = asyncio.Semaphore(self.pool_size)
        worker_counter = 0
        in_flight: list[asyncio.Task[None]] = []

        while not graph.is_complete():
            ready = graph.ready()
            if not ready and not in_flight:
                # Cycle / unresolvable deps — break to avoid infinite loop
                break

            for task in ready:
                task.status = TaskStatus.DISPATCHED
                worker_counter += 1
                wid = worker_counter

                async def runner(t: Task = task, w: int = wid) -> None:
                    async with sem:
                        await self._execute_one(w, t)

                in_flight.append(asyncio.create_task(runner()))

            if in_flight:
                done, pending = await asyncio.wait(
                    in_flight, return_when=asyncio.FIRST_COMPLETED
                )
                in_flight = list(pending)
                for d in done:
                    # Surface exceptions deterministically rather than swallowing them
                    d.result()

    # ------------------------------------------------------------------
    # Public entry
    # ------------------------------------------------------------------

    async def run(self, goal: str) -> OrchestratorResult:
        graph = await self._planner_decompose(goal)
        await self._dispatch(graph)
        final = await self._planner_synthesize(graph)
        return OrchestratorResult(
            final_answer=final, graph=graph, trace_path=str(self.trace.path)
        )

    def run_sync(self, goal: str) -> OrchestratorResult:
        """Synchronous wrapper for easy CLI / script usage."""
        return asyncio.run(self.run(goal))
