"""OpenAI-compatible HTTP client for Xiaomi MiMo API.

Captures the `reasoning_content` field separately from `content` so callers
can persist the model's chain-of-thought for auditing, replay, and eval.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

DEFAULT_BASE_URL = "https://platform.xiaomimimo.com/v1"
DEFAULT_REASONING_MODEL = "mimo-2.5-reasoning"
DEFAULT_FAST_MODEL = "mimo-2.5-flash"


@dataclass(frozen=True)
class MiMoResponse:
    """Decoded chat completion with reasoning_content split out."""

    content: str
    reasoning: str
    model: str
    usage: dict[str, int]
    raw: dict[str, Any]

    @property
    def output(self) -> str:
        """Alias for content (matches Hermes Agent response naming)."""
        return self.content


class MiMoClient:
    """Synchronous client for MiMo's chat completion endpoint.

    Args:
        api_key: MiMo API key. Defaults to env var ``MIMO_API_KEY``.
        base_url: API base URL. Defaults to env var ``MIMO_BASE_URL`` or the public endpoint.
        timeout: Request timeout in seconds. Defaults to 120.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("MIMO_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "MiMo API key required — pass api_key=... or set MIMO_API_KEY env var"
            )
        self.base_url = base_url or os.environ.get("MIMO_BASE_URL", DEFAULT_BASE_URL)
        self.timeout = timeout
        self._http = httpx.Client(timeout=timeout)

    def __enter__(self) -> MiMoClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    @retry(
        retry=retry_if_exception_type((httpx.TransportError, httpx.HTTPStatusError)),
        wait=wait_exponential(multiplier=1, min=2, max=20),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        **extra: Any,
    ) -> MiMoResponse:
        """Call ``/chat/completions`` and return a parsed MiMoResponse.

        Retries up to 4 times with exponential backoff on transport errors and HTTP 5xx.
        """
        payload: dict[str, Any] = {
            "model": model or DEFAULT_REASONING_MODEL,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        payload.update(extra)

        resp = self._http.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()

        choice = data.get("choices", [{}])[0]
        msg = choice.get("message", {})
        content = msg.get("content", "") or ""
        # MiMo V2.5 reasoning models return chain-of-thought in this field
        reasoning = msg.get("reasoning_content", "") or ""

        return MiMoResponse(
            content=content,
            reasoning=reasoning,
            model=data.get("model", payload["model"]),
            usage=data.get("usage", {}),
            raw=data,
        )

    def reason(
        self,
        prompt: str,
        system: str | None = None,
        model: str | None = None,
    ) -> MiMoResponse:
        """Convenience wrapper for single-prompt reasoning calls.

        Uses ``mimo-2.5-reasoning`` by default to capture explicit chain-of-thought.
        """
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(
            messages,
            model=model or os.environ.get("MIMO_REASONING_MODEL", DEFAULT_REASONING_MODEL),
        )

    def fast(self, prompt: str, system: str | None = None) -> MiMoResponse:
        """Single-prompt call against the fast/flash model for low-latency subtasks."""
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(
            messages,
            model=os.environ.get("MIMO_FAST_MODEL", DEFAULT_FAST_MODEL),
        )
