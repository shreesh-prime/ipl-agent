"""LLM client with token and cost tracking."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

# USD per million tokens: (input, output, 5-minute cache write, cache read).
# Source: https://platform.claude.com/docs/en/about-claude/pricing (checked Dec 2026).
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-sonnet-5-6": (2.00, 10.00, 2.50, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
    "claude-opus-5-6": (4.00, 20.00, 5.00, 0.20),
    # OpenAI, from https://developers.openai.com/api/docs/pricing (checked Dec 2026, short context).
    # Cache writes aren't billed separately on the Chat Completions path used here.
    "gpt-6.2-sol": (2.00, 10.00, 0.0, 0.10),  # priced like Sonnet 5.6
    "gpt-6-luna": (0.10, 0.50, 0.0, 0.01),  # priced like Haiku 5.5
}


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_write_tokens += other.cache_write_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cost_usd += other.cost_usd
        self.calls += other.calls


def cost_for(model: str, usage: Usage) -> float:
    if model not in PRICES:
        return 0.0
    inp, out, write, read = PRICES[model]
    return (
        usage.input_tokens * inp
        + usage.output_tokens * out
        + usage.cache_write_tokens * write
        + usage.cache_read_tokens * read
    ) / 1_000_000


@dataclass
class LLMResponse:
    text: str
    usage: Usage = field(default_factory=Usage)
    stop_reason: str = "end_turn"  # "max_tokens" means the reply was cut off

    @property
    def truncated(self) -> bool:
        return self.stop_reason == "max_tokens"


class LLM(Protocol):
    model: str

    def complete(self, system: str, messages: list[dict[str, Any]], max_tokens: int = 1024) -> LLMResponse: ...


class AnthropicLLM:
    def __init__(self, model: str) -> None:
        import anthropic

        self.model = model
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY

    def complete(self, system: str, messages: list[dict[str, Any]], max_tokens: int = 1024) -> LLMResponse:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            # The system prompt (schema + rules) is identical on every call, so cache it.
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=messages,  # type: ignore[arg-type]  # plain dicts in the SDK's message shape
        )
        text = "".join(b.text for b in resp.content if b.type == "text")
        u = resp.usage
        usage = Usage(
            input_tokens=u.input_tokens or 0,
            output_tokens=u.output_tokens or 0,
            cache_write_tokens=u.cache_creation_input_tokens or 0,
            cache_read_tokens=u.cache_read_input_tokens or 0,
            calls=1,
        )
        usage.cost_usd = cost_for(self.model, usage)
        return LLMResponse(text=text, usage=usage, stop_reason=resp.stop_reason or "end_turn")


class OpenAILLM:
    """Same interface as AnthropicLLM, so the agent and the eval can swap providers."""

    def __init__(self, model: str) -> None:
        from openai import OpenAI

        self.model = model
        self.client = OpenAI()  # reads OPENAI_API_KEY

    def complete(self, system: str, messages: list[dict[str, Any]], max_tokens: int = 1024) -> LLMResponse:
        resp = self.client.chat.completions.create(
            model=self.model,
            max_completion_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, *messages],  # type: ignore[list-item]
        )
        choice = resp.choices[0]
        u = resp.usage
        cached = (u.prompt_tokens_details.cached_tokens or 0) if u and u.prompt_tokens_details else 0
        usage = Usage(
            input_tokens=(u.prompt_tokens - cached) if u else 0,
            output_tokens=u.completion_tokens if u else 0,
            cache_read_tokens=cached,  # OpenAI caches long repeated prompts automatically
            calls=1,
        )
        usage.cost_usd = cost_for(self.model, usage)
        stop = "max_tokens" if choice.finish_reason == "length" else "end_turn"
        return LLMResponse(text=choice.message.content or "", usage=usage, stop_reason=stop)


def make_llm(model: str) -> LLM:
    """Pick the provider from the model name: claude-* is Anthropic, anything else OpenAI."""
    if model.startswith("claude-"):
        return AnthropicLLM(model)
    return OpenAILLM(model)
