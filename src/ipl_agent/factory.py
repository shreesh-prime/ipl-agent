"""One place that assembles an agent from settings, used by the CLI, the MCP server and the web app."""
from __future__ import annotations

from .config import Settings
from .db import Backend, make_backend
from .graph import Agent
from .llm import make_llm
from .prompts import RETRIEVAL_PROMPTS
from .rag import Knowledge


def build_agent(
    settings: Settings,
    prompt_version: str,
    *,
    backend: Backend | None = None,
    retrieval: str | None = None,
    k_examples: int = 3,
    use_router: bool = False,
    explain: bool = True,
) -> Agent:
    retrieval = retrieval or settings.retrieval
    needs_knowledge = prompt_version in RETRIEVAL_PROMPTS or use_router
    return Agent(
        make_llm(settings.model),
        backend or make_backend(settings),
        prompt_version,
        settings.max_attempts,
        explain=explain,
        knowledge=Knowledge.build(retrieval) if needs_knowledge else None,
        k_examples=k_examples,
        use_router=use_router,
        router_llm=make_llm(settings.router_model) if use_router else None,
        answer_llm=make_llm(settings.answer_model) if settings.answer_model else None,
    )
