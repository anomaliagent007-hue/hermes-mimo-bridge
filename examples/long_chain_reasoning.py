"""Single-prompt long-chain reasoning example.

Usage:
    export MIMO_API_KEY=sk-mimo-...
    python examples/long_chain_reasoning.py "Plan a 4-day Bali trip on USD 800"
"""

from __future__ import annotations

import sys

from hermes_mimo_bridge import ReasoningPipeline


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: python examples/long_chain_reasoning.py <task>")
        sys.exit(1)
    task = " ".join(sys.argv[1:])

    pipeline = ReasoningPipeline()
    result = pipeline.run(task)

    print("=" * 70)
    print("FINAL ANSWER")
    print("=" * 70)
    print(result.final_answer)
    print()
    print("=" * 70)
    print(f"Trace persisted: {result.trace_path}")
    print(f"Subgoals processed: {len(result.subgoal_outputs)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
