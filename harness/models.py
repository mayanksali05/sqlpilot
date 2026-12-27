"""Model clients.

Every provider we use speaks the OpenAI chat-completions API, so one client
with a swappable base_url covers Ollama, llama.cpp, Groq, Gemini, OpenRouter, Nebius
and Amazon Bedrock.
FakeModel returns scripted replies so the harness can be tested without tokens.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

# name -> (base_url, env var holding the API key, or None for local servers)
PROVIDERS: dict[str, tuple[str, str | None]] = {
    "ollama": ("http://localhost:11434/v1", None),
    "llamacpp": ("http://localhost:8080/v1", None),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "nebius": ("https://api.tokenfactory.nebius.com/v1/", "NEBIUS_API_KEY"),
    # Bedrock's Mantle endpoint in Mumbai. For another AWS region, change ap-south-1.
    "bedrock": ("https://bedrock-mantle.ap-south-1.api.aws/v1", "AWS_BEARER_TOKEN_BEDROCK"),
}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string, validated later by tools.dispatch


@dataclass
class ModelReply:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0

    def as_message(self) -> dict[str, Any]:
        """The assistant message to append to the conversation."""
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in self.tool_calls
            ]
        return msg


class ChatModel:
    """OpenAI-compatible chat client with retry and backoff."""

    def __init__(
        self,
        provider: str,
        model: str,
        base_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        max_retries: int = 6,
        request_timeout_s: float = 120.0,
    ):
        from openai import OpenAI  # imported here so tests don't need a key

        if provider not in PROVIDERS and base_url is None:
            raise ValueError(f"Unknown provider {provider!r}; pass base_url or use {list(PROVIDERS)}")
        default_url, key_env = PROVIDERS.get(provider, (base_url, None))
        api_key = os.environ.get(key_env, "") if key_env else "not-needed"
        if key_env and not api_key:
            raise RuntimeError(f"Set the {key_env} environment variable to use {provider}")
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self._client = OpenAI(
            base_url=base_url or default_url,
            api_key=api_key,
            timeout=request_timeout_s,
            max_retries=0,  # we do our own backoff below
        )

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ModelReply:
        from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

        kwargs: dict[str, Any] = dict(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        if tools:
            kwargs["tools"] = tools
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            start = time.time()
            try:
                resp = self._client.chat.completions.create(**kwargs)
                break
            except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError):
                if attempt == self.max_retries:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 60.0)
        msg = resp.choices[0].message
        usage = resp.usage
        return ModelReply(
            content=msg.content or "",
            tool_calls=[
                ToolCall(id=tc.id, name=tc.function.name, arguments=tc.function.arguments or "{}")
                for tc in (msg.tool_calls or [])
            ],
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_s=time.time() - start,
        )


class FakeModel:
    """Scripted model for tests. Each chat() call pops the next reply."""

    provider = "fake"
    model = "fake"

    def __init__(self, replies: list[ModelReply]):
        self._replies = list(replies)
        self.calls: list[list[dict]] = []

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ModelReply:
        self.calls.append([dict(m) for m in messages])
        if not self._replies:
            raise RuntimeError("FakeModel ran out of scripted replies")
        return self._replies.pop(0)


def tool_reply(name: str, arguments: str, call_id: str = "call_1", tokens: int = 10) -> ModelReply:
    """Shortcut for building a scripted tool-call reply in tests."""
    return ModelReply(
        tool_calls=[ToolCall(id=call_id, name=name, arguments=arguments)],
        prompt_tokens=tokens,
        completion_tokens=tokens,
    )
