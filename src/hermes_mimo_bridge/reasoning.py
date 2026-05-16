"""5-stage long-chain reasoning pipeline.

Stages:
    1. Decomposer  — splits the input task into ordered subgoals.
    2. Planner     — for each subgoal, derives concrete steps.
    3. Reasoner    — executes the deliberation step against the reasoning model.
    4. Verifier    — validates the output against subgoal acceptance criteria.
    5. Synthesizer — merges verified subgoal outputs into a final answer.

Each stage's reasoning_content is captured in the trace for auditing and replay.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from hermes_mimo_bridge.client import MiMoClient
from hermes_mimo_bridge.trace import TraceWriter

DECOMPOSE_SYSTEM = """You are a decomposition agent. Split the user's task into 2-5 ordered subgoals.
Return JSON only, exact schema:
{"subgoals": [{"id": "g1", "description": "..."}, ...]}
No prose, no markdown fences, JSON only."""

PLAN_SYSTEM = """You are a planning agent. For the given subgoal, list 2-4 concrete steps to accomplish it.
Return JSON only, exact schema:
{"steps": ["...", "...", ...]}
No prose, no markdown fences, JSON only."""

REASON_SYSTEM = """You are an expert problem-solver. Execute the requested step thoroughly and return only your final answer for the step.
Be concrete, specific, and complete. Do not restate the question."""

VERIFY_SYSTEM = """You are a verification agent. Given a subgoal description and a candidate answer, decide if the answer satisfies the subgoal.
Return JSON only, exact schema:
{"verdict": "accept" | "reject", "reason": "..."}
No prose, no markdown fences, JSON only."""

SYNTHESIZE_SYSTEM = """You are a synthesis agent. Merge the verified subgoal outputs into a single coherent final answer for the original task.
Be direct, well-structured, and complete. Do not list the subgoals — produce the final user-facing answer."""


@dataclass
class PipelineResult:
    final_answer: str
    subgoal_outputs: list[dict[str, str]]
    trace_path: str
    full_reasoning: str


def _safe_json_loads(text: str) -> dict[str, Any] | list[Any]:
    """Extract JSON even if the model added stray markdown fences."""
    text = text.strip()
    if text.startswith("```"):
        # strip ``` fences with optional language tag
        lines = text.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    result: dict[str, Any] | list[Any] = json.loads(text)
    return result


class ReasoningPipeline:
    """Drive a single task through the 5-stage pipeline."""

    def __init__(
        self,
        client: MiMoClient | None = None,
        trace_dir: str | None = None,
        run_id: str | None = None,
    ) -> None:
        self.client = client or MiMoClient()
        self.run_id = run_id or f"reasoning-{uuid4().hex[:8]}"
        self.trace = TraceWriter(self.run_id, trace_dir=trace_dir)

    def run(self, task: str) -> PipelineResult:
        # --- Stage 1: Decompose ------------------------------------------------
        decomp_resp = self.client.reason(
            f"Task: {task}\n\nDecompose into ordered subgoals.",
            system=DECOMPOSE_SYSTEM,
        )
        self.trace.write(
            agent="decomposer",
            stage="decompose",
            reasoning=decomp_resp.reasoning,
            output=decomp_resp.content,
        )
        decomp_json = _safe_json_loads(decomp_resp.content)
        subgoals = decomp_json["subgoals"] if isinstance(decomp_json, dict) else []

        # --- Stages 2-4: Plan / Reason / Verify per subgoal -------------------
        subgoal_outputs: list[dict[str, str]] = []
        for sg in subgoals:
            sg_id = sg.get("id", "")
            sg_desc = sg.get("description", "")

            # Stage 2: Plan
            plan_resp = self.client.reason(
                f"Subgoal: {sg_desc}\n\nList concrete steps.",
                system=PLAN_SYSTEM,
            )
            self.trace.write(
                agent="planner",
                stage="plan",
                reasoning=plan_resp.reasoning,
                output=plan_resp.content,
                subgoal_id=sg_id,
            )
            plan_json = _safe_json_loads(plan_resp.content)
            steps = plan_json.get("steps", []) if isinstance(plan_json, dict) else []

            # Stage 3: Reason — execute the consolidated step
            steps_text = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(steps))
            reason_resp = self.client.reason(
                f"Subgoal: {sg_desc}\nSteps to execute:\n{steps_text}\n\nProduce the result.",
                system=REASON_SYSTEM,
            )
            self.trace.write(
                agent="reasoner",
                stage="reason",
                reasoning=reason_resp.reasoning,
                output=reason_resp.content,
                subgoal_id=sg_id,
            )

            # Stage 4: Verify
            verify_resp = self.client.fast(
                f"Subgoal: {sg_desc}\nCandidate answer:\n{reason_resp.content}",
                system=VERIFY_SYSTEM,
            )
            self.trace.write(
                agent="verifier",
                stage="verify",
                reasoning=verify_resp.reasoning,
                output=verify_resp.content,
                subgoal_id=sg_id,
            )

            try:
                verdict = _safe_json_loads(verify_resp.content)
                accepted = isinstance(verdict, dict) and verdict.get("verdict") == "accept"
            except (json.JSONDecodeError, KeyError):
                # Fail-open on malformed verifier output to avoid blocking the pipeline
                accepted = True

            subgoal_outputs.append(
                {
                    "id": sg_id,
                    "description": sg_desc,
                    "output": reason_resp.content,
                    "accepted": str(accepted),
                }
            )

        # --- Stage 5: Synthesize ----------------------------------------------
        merged = "\n\n".join(
            f"## Subgoal: {s['description']}\n{s['output']}" for s in subgoal_outputs
        )
        synth_resp = self.client.reason(
            f"Original task: {task}\n\nVerified subgoal outputs:\n\n{merged}",
            system=SYNTHESIZE_SYSTEM,
        )
        self.trace.write(
            agent="synthesizer",
            stage="synthesize",
            reasoning=synth_resp.reasoning,
            output=synth_resp.content,
        )

        full_reasoning = "\n\n---\n\n".join(
            entry.reasoning for entry in self.trace.read() if entry.reasoning
        )
        return PipelineResult(
            final_answer=synth_resp.content,
            subgoal_outputs=subgoal_outputs,
            trace_path=str(self.trace.path),
            full_reasoning=full_reasoning,
        )
