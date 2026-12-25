"""Public web app: a REST API around the agent, plus the chat page.

    GET  /                 the chat page (static/index.html) with the Tableau dashboard
    POST /api/ask          {"question": "..."} -> answer, SQL, rows, retrieved context, cost
    GET  /api/suggestions  example questions for the page
    GET  /api/health       liveness check for the load balancer

Because anyone on the internet can call /api/ask and every call costs money, there are two
limits: a per-visitor hourly cap, and a daily spending cap across all visitors. When the daily
budget is used up the API says so instead of calling the model.

Run locally:  uvicorn ipl_agent.web:app --reload
"""
from __future__ import annotations

import datetime as dt
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import Settings, load_dotenv
from .db import Backend, QueryResult, make_backend
from .graph import Agent, Turn

STATIC = Path(__file__).parent / "static"

SUGGESTIONS = [
    {"q": "Who scored the most runs in 2024?", "kind": "Batting"},
    {"q": "Which bowler has the best death-over economy, minimum 600 balls?", "kind": "Bowling"},
    {"q": "How did MS Dhoni's strike rate change across the three phases?", "kind": "Batting"},
    {"q": "Who took the most wickets for Mumbai Indians in 2013?", "kind": "Teams"},
    {"q": "What is the Impact Player rule?", "kind": "Rules"},
]


class PastTurn(BaseModel):
    question: str = Field(max_length=300)
    answer: str = Field(max_length=1200)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=300)
    history: list[PastTurn] = Field(default_factory=list, max_length=8)


class LockedBackend:
    """DuckDB connections aren't safe to share across threads, so queries take turns.
    Only the database call is locked; model calls from different visitors still overlap."""

    def __init__(self, inner: Backend) -> None:
        self.inner = inner
        self.name = inner.name
        self._lock = threading.Lock()

    def run(self, sql: str, max_rows: int | None = None) -> QueryResult:
        with self._lock:
            return self.inner.run(sql, max_rows)


class Limits:
    """Per-visitor rate limit and a global daily budget, kept in memory (one server instance)."""

    def __init__(self, per_hour: int, daily_budget_usd: float) -> None:
        self.per_hour = per_hour
        self.daily_budget = daily_budget_usd
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._day = dt.date.today()
        self.spent_today = 0.0
        self._lock = threading.Lock()

    def check(self, visitor: str) -> str | None:
        """Return a reason to refuse the request, or None if it may go ahead."""
        now = time.time()
        with self._lock:
            if dt.date.today() != self._day:
                self._day, self.spent_today = dt.date.today(), 0.0
            if self.spent_today >= self.daily_budget:
                return "The demo has reached today's question budget. It resets at midnight UTC; the code is on GitHub if you'd like to run it yourself."
            hits = self._hits[visitor]
            while hits and now - hits[0] > 3600:
                hits.popleft()
            if len(hits) >= self.per_hour:
                return f"You've asked {self.per_hour} questions in the last hour, which is this demo's limit. Try again a little later."
            hits.append(now)
            return None

    def record(self, cost: float) -> None:
        with self._lock:
            self.spent_today += cost


def _visitor(request: Request) -> str:
    # AWS's load balancer appends the address it saw to X-Forwarded-For, so the last entry is the
    # real client. Earlier entries come from the client and could be faked to dodge the limit.
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[-1].strip() or (request.client.host if request.client else "unknown")


def _jsonable_rows(result: QueryResult | None, limit: int = 50) -> list[list[Any]]:
    if result is None:
        return []
    return [list(r.values()) for r in result.as_dicts()[:limit]]


# v7 = RAG examples plus stated assumptions for questions with more than one fair reading.
DEFAULT_SITE_PROMPT = "v7"


def create_app(agent: Agent | None = None, limits: Limits | None = None) -> FastAPI:
    load_dotenv()

    settings = Settings()
    limits = limits or Limits(
        per_hour=int(os.environ.get("RATE_LIMIT_PER_HOUR", "20")),
        daily_budget_usd=float(os.environ.get("DAILY_BUDGET_USD", "0.25")),
    )
    state: dict[str, Any] = {"agent": agent}

    def get_agent() -> Agent:
        if state["agent"] is None:
            from .factory import build_agent
            backend = LockedBackend(make_backend(settings))
            state["agent"] = build_agent(settings, os.environ.get("IPL_PROMPT_VERSION", DEFAULT_SITE_PROMPT), backend=backend, use_router=True)
        return state["agent"]  # type: ignore[no-any-return]

    app = FastAPI(title="IPL Analytics Agent", version="0.2.0")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "spent_today_usd": round(limits.spent_today, 4), "budget_usd": limits.daily_budget}

    @app.get("/api/suggestions")
    def suggestions() -> list[dict[str, str]]:
        return SUGGESTIONS

    @app.post("/api/ask")
    def ask(body: AskRequest, request: Request) -> dict[str, Any]:
        refusal = limits.check(_visitor(request))
        if refusal:
            raise HTTPException(status_code=429, detail=refusal)
        agent_ = get_agent()
        history: list[Turn] = [{"question": t.question, "answer": t.answer} for t in body.history]
        out = agent_.ask(body.question.strip(), history)
        limits.record(out.usage.cost_usd)
        return {
            "question": out.question,
            "route": out.route,
            "answer": out.answer,
            "assumptions": out.assumptions,
            "standalone": out.standalone,
            "sql": out.sql,
            "columns": out.result.columns if out.result else [],
            "rows": _jsonable_rows(out.result),
            "row_count": len(out.result.rows) if out.result else 0,
            "retries": out.retries,
            "attempts": [{"sql": a["sql"], "problem": a["problem"]} for a in out.attempts],
            "retrieved_examples": out.retrieved_examples,
            "sources": out.sources,
            "model": agent_.llm.model,  # wrote the SQL
            "answer_model": agent_.answer_llm.model,  # wrote the prose
            "cost_usd": round(out.usage.cost_usd, 5),
            "latency_s": round(out.latency_s, 2),
        }

    return app


app = create_app()
