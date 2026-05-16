"""Benchmark harness — compare MiMo against other providers on identical prompts.

Usage:
    python -m hermes_mimo_bridge.eval --task "Explain GHOSTDAG consensus" --runs 3

Prints latency, token usage, and saves outputs side-by-side for human review.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from hermes_mimo_bridge.client import MiMoClient


@dataclass
class BenchmarkRun:
    provider: str
    model: str
    prompt: str
    output: str
    reasoning: str
    latency_s: float
    prompt_tokens: int
    completion_tokens: int


def run_mimo(prompt: str, model: str | None = None) -> BenchmarkRun:
    client = MiMoClient()
    start = time.monotonic()
    resp = client.reason(prompt, model=model)
    latency = time.monotonic() - start
    return BenchmarkRun(
        provider="xiaomi-mimo",
        model=resp.model,
        prompt=prompt,
        output=resp.content,
        reasoning=resp.reasoning,
        latency_s=latency,
        prompt_tokens=resp.usage.get("prompt_tokens", 0),
        completion_tokens=resp.usage.get("completion_tokens", 0),
    )


def benchmark(prompt: str, runs: int = 3, output_dir: str = "./traces/benchmarks") -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    results: list[BenchmarkRun] = []
    for i in range(runs):
        print(f"[run {i + 1}/{runs}] dispatching to MiMo...")
        results.append(run_mimo(prompt))

    out_path = Path(output_dir) / f"benchmark-{int(time.time())}.json"
    out_path.write_text(json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2))

    latencies = [r.latency_s for r in results]
    completions = [r.completion_tokens for r in results]

    print()
    print(f"runs:                {len(results)}")
    print(f"latency (s):         min={min(latencies):.2f}  median={statistics.median(latencies):.2f}  max={max(latencies):.2f}")
    print(f"completion tokens:   min={min(completions)}  median={int(statistics.median(completions))}  max={max(completions)}")
    print(f"saved to:            {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark MiMo on a prompt")
    parser.add_argument("--task", required=True, help="Prompt to benchmark")
    parser.add_argument("--runs", type=int, default=3, help="Number of runs")
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("TRACE_DIR", "./traces") + "/benchmarks",
    )
    args = parser.parse_args()
    benchmark(args.task, runs=args.runs, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
