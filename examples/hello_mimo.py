"""Minimal hello-world client example.

Usage:
    export MIMO_API_KEY=sk-mimo-...
    python examples/hello_mimo.py
"""

from __future__ import annotations

from hermes_mimo_bridge import MiMoClient


def main() -> None:
    with MiMoClient() as client:
        resp = client.reason(
            "Explain GHOSTDAG consensus in 3 short paragraphs.",
        )
        print("--- output ---")
        print(resp.output)
        print()
        print("--- reasoning_content (chain-of-thought) ---")
        print(resp.reasoning or "(no reasoning_content returned)")
        print()
        print(f"--- model={resp.model} usage={resp.usage} ---")


if __name__ == "__main__":
    main()
