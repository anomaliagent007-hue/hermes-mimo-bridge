"""Multi-agent research pipeline example.

Spins up Planner / Worker pool / Critic to research a topic.

Usage:
    export MIMO_API_KEY=sk-mimo-...
    python examples/research_pipeline.py "Compare BlockDAG vs traditional blockchain"
"""

from __future__ import annotations

import sys

from hermes_mimo_bridge import MultiAgentOrchestrator


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: python examples/research_pipeline.py <topic>")
        sys.exit(1)
    topic = " ".join(sys.argv[1:])

    orch = MultiAgentOrchestrator(worker_pool_size=4)
    result = orch.run_sync(topic)

    print("=" * 70)
    print("FINAL ANSWER")
    print("=" * 70)
    print(result.final_answer)
    print()
    print("=" * 70)
    print("TASK GRAPH")
    print("=" * 70)
    for t in result.graph.tasks:
        deps = ", ".join(t.depends_on) or "(none)"
        print(f"  [{t.status.value}] {t.id} (deps: {deps}) — attempts={t.attempts}")
        print(f"      {t.description[:120]}")
    print()
    print(f"Trace: {result.trace_path}")


if __name__ == "__main__":
    main()
