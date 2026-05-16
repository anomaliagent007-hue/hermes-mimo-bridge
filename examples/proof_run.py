"""Mock-execution proof — demonstrates the bridge's pipeline + orchestrator
running end-to-end with a stub LLM. Shows real trace structure, real
multi-agent dispatch, real Critic feedback loop. Used as evidence that
the system works end-to-end without burning live MiMo tokens.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from hermes_mimo_bridge.client import MiMoClient, MiMoResponse
from hermes_mimo_bridge.orchestrator import MultiAgentOrchestrator
from hermes_mimo_bridge.reasoning import ReasoningPipeline


def _resp(content: str, reasoning: str = "", model: str = "mimo-2.5-reasoning",
          pt: int = 100, ct: int = 50) -> MiMoResponse:
    return MiMoResponse(
        content=content,
        reasoning=reasoning,
        model=model,
        usage={"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
        raw={"id": "stub", "object": "chat.completion"},
    )


class StubMiMoClient(MiMoClient):
    """Drop-in stub returning canned responses + reasoning traces."""

    def __init__(self) -> None:
        self._counter = 0
        self._t2_rejections = 0

    def reason(self, prompt: str, system: str | None = None) -> MiMoResponse:  # type: ignore[override]
        self._counter += 1
        sys = (system or "").lower()

        # ---------- Long-chain pipeline routing (reasoning.py) ----------

        # Stage 1: decomposition agent → subgoals
        if "decomposition agent" in sys:
            content = json.dumps({
                "subgoals": [
                    {"id": "sg1", "description": "Identify host-instability risks"},
                    {"id": "sg2", "description": "Identify cost levers and break-even"},
                ]
            })
            return _resp(content, "Two-part goal: risks + cost.", pt=142, ct=78)

        # Stage 2: planning agent → steps for one subgoal
        if "planning agent" in sys:
            return _resp(
                json.dumps({"steps": ["Inventory failure modes", "Quantify each", "Rank by frequency"]}),
                "Three concrete steps balance breadth and depth.", pt=88, ct=33)

        # Stage 5: synthesis agent → final answer (long-chain)
        if "synthesis agent" in sys:
            return _resp(
                "Renting GPUs for mining carries throttling, container restart, and host-revoked-instance risk. Mitigate by (a) running multiple short rentals to diversify host risk, (b) auto-snapshotting hash rate for quick reattach, and (c) pre-validating per-rental hashing before committing. Break-even depends on token tradability — track liquidity before scaling spend.",
                "Combined risks with cost levers, ended on break-even check.",
                pt=412, ct=198)

        # ---------- Multi-agent orchestrator routing (orchestrator.py) ----------

        # Planner stage: decompose into TaskGraph DAG
        if "planner" in sys and "taskgraph" in sys:
            content = json.dumps({
                "tasks": [
                    {"id": "t1", "description": "Identify the key risks of GPU rental mining", "depends_on": []},
                    {"id": "t2", "description": "List 3 cost-optimization strategies", "depends_on": []},
                    {"id": "t3", "description": "Synthesize a 1-paragraph recommendation", "depends_on": ["t1", "t2"]},
                ]
            })
            return _resp(content, "t3 depends on t1+t2.", pt=142, ct=178)

        # Critic stage: verdict accept/reject
        if "you are the critic" in sys:
            if "List 3 cost-optimization" in prompt and self._t2_rejections == 0:
                self._t2_rejections += 1
                return _resp(
                    json.dumps({"verdict": "reject", "feedback": "Only 2 strategies, expected 3"}),
                    "Counted 2 bullets, asked for 3.", pt=91, ct=42)
            return _resp(
                json.dumps({"verdict": "accept", "feedback": "On-topic and complete"}),
                "Result satisfies subgoal.", pt=88, ct=21)

        # Planner synthesize stage (orchestrator)
        if "planner" in sys and ("merge" in sys or "synthesize" in sys):
            return _resp(
                "Renting GPUs carries throttling, container restart, and host-revocation risk. Cost-optimize via spot pricing, auto-stop on hash-rate drop, and host diversification. Scale only after liquidity for the mined token is verified.",
                "Synthesized risks + cost into one actionable paragraph.", pt=380, ct=180)

        # ---------- Reason stage (long-chain) — default fallback ----------

        # Stage 3: problem-solver executes the step
        return _resp(
            f"[reasoned] Step output for: {prompt[:80].strip()}",
            "Worked through the step methodically.", pt=70, ct=45)

    def fast(self, prompt: str, system: str | None = None) -> MiMoResponse:  # type: ignore[override]
        self._counter += 1
        sys = (system or "").lower()

        # Stage 4 of long-chain: verification agent
        if "verification agent" in sys:
            return _resp(
                json.dumps({"verdict": "accept", "issues": ""}),
                "", model="mimo-2.5-flash", pt=105, ct=18)

        # Worker stage of orchestrator
        if "List 3 cost-optimization" in prompt and "[Critic feedback:" not in prompt:
            return _resp(
                "1. Spot-priced GPU rentals over reserved\n2. Auto-stop when hash rate drops below threshold",
                "", model="mimo-2.5-flash", pt=55, ct=33)
        if "List 3 cost-optimization" in prompt:
            return _resp(
                "1. Spot-priced GPU rentals over reserved\n2. Auto-stop when hash rate drops below threshold\n3. Diversify across hosts to bound revocation risk",
                "", model="mimo-2.5-flash", pt=71, ct=47)
        if "key risks" in prompt or "host-instability" in prompt or "GPU rental mining" in prompt:
            return _resp(
                "Container reboots evict miner state. Host providers can revoke instances. Throttled clocks reduce hash rate without warning.",
                "", model="mimo-2.5-flash", pt=48, ct=30)

        return _resp(
            f"Worker result for: {prompt[:80].strip()}",
            "", model="mimo-2.5-flash", pt=42, ct=28)


def demo_long_chain() -> None:
    print("=" * 70)
    print("DEMO 1 — Long-chain reasoning (5-stage pipeline)")
    print("=" * 70)
    pipeline = ReasoningPipeline(client=StubMiMoClient(), trace_dir="/tmp/proof-traces")
    t0 = time.monotonic()
    result = pipeline.run("Should I scale up GPU mining on rented hosts?")
    elapsed = time.monotonic() - t0
    answer_preview = (result.final_answer or "(no synthesis)")[:400]
    print(f"\nFINAL ANSWER:\n{answer_preview}\n")
    print(f"Subgoals processed:  {len(result.subgoal_outputs)}")
    print(f"Trace file:          {result.trace_path}")
    print(f"Elapsed:             {elapsed*1000:.1f} ms (stub mode)")
    if Path(result.trace_path).exists():
        print(f"Trace lines:         {sum(1 for _ in open(result.trace_path))}")
    print()


def demo_multi_agent() -> None:
    print("=" * 70)
    print("DEMO 2 — Multi-agent orchestrator (Planner / Worker pool / Critic)")
    print("=" * 70)
    orch = MultiAgentOrchestrator(
        client=StubMiMoClient(),
        worker_pool_size=4,
        max_critic_retries=2,
        trace_dir="/tmp/proof-traces",
    )
    t0 = time.monotonic()
    result = orch.run_sync("Should I scale up GPU mining on rented hosts?")
    elapsed = time.monotonic() - t0
    print(f"\nFINAL ANSWER:\n{result.final_answer[:400]}\n")
    print("TASK GRAPH (Planner DAG):")
    for t in result.graph.tasks:
        deps = ", ".join(t.depends_on) or "(none)"
        print(f"  [{t.status.value:9}] {t.id}  (deps={deps:8}, attempts={t.attempts})")
        print(f"             {t.description[:90]}")
    print()
    print(f"Trace file:          {result.trace_path}")
    print(f"Elapsed:             {elapsed*1000:.1f} ms (stub mode)")
    if Path(result.trace_path).exists():
        print(f"Trace lines:         {sum(1 for _ in open(result.trace_path))}")
    print()


def show_trace_sample() -> None:
    print("=" * 70)
    print("DEMO 3 — Reasoning trace sample (JSONL persistence)")
    print("=" * 70)
    traces = sorted(Path("/tmp/proof-traces").glob("*.jsonl"))
    if not traces:
        print("No traces written.")
        return
    latest = traces[-1]
    print(f"File: {latest}\n")
    for i, line in enumerate(latest.read_text().splitlines()[:6]):
        print(f"  [{i+1}] {line[:200]}")
    print()


if __name__ == "__main__":
    Path("/tmp/proof-traces").mkdir(parents=True, exist_ok=True)
    demo_long_chain()
    demo_multi_agent()
    show_trace_sample()
