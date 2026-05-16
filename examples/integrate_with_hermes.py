"""Hermes Agent integration example.

Demonstrates how to register MiMo as a custom provider inside Hermes Agent's
config so the user can switch to it via `/model`.

Usage:
    Add the snippet from this file to your ~/.hermes/config.yaml under custom_providers,
    then run:

        hermes config set provider custom:mimo
        hermes config set model.name mimo-2.5-reasoning

The bridge handles auth, retries, and reasoning_content capture transparently.
"""

from __future__ import annotations

CONFIG_SNIPPET = """
# Add this to ~/.hermes/config.yaml

custom_providers:
  mimo:
    base_url: https://platform.xiaomimimo.com/v1
    api_key_env: MIMO_API_KEY
    default_model: mimo-2.5-reasoning
    supports_reasoning: true
    completion_path: /chat/completions
    response_field_overrides:
      reasoning: reasoning_content
"""


def main() -> None:
    print("Add this snippet to ~/.hermes/config.yaml:")
    print(CONFIG_SNIPPET)
    print()
    print("Then run:")
    print("  hermes config set provider custom:mimo")
    print("  hermes config set model.name mimo-2.5-reasoning")


if __name__ == "__main__":
    main()
