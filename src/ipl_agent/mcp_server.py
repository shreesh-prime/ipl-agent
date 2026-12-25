"""MCP server exposing the warehouse to any MCP client (Claude Desktop, Claude Code, etc.).

Tools:
  describe_schema  - the tables and columns the agent can query
  run_query        - run one read-only SQL query (guarded, row-limited)
  ask_ipl          - ask a question in plain English; runs the full agent

Run with:  ipl-agent mcp      (stdio transport)
"""
from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from .config import Settings
from .db import Backend, make_backend
from .schema import SCHEMA

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True)


def build_server(backend: Backend | None = None, settings: Settings | None = None) -> MCPServer:
    settings = settings or Settings()
    state: dict[str, Any] = {"backend": backend}

    def get_backend() -> Backend:
        if state["backend"] is None:
            state["backend"] = make_backend(settings)
        return state["backend"]  # type: ignore[no-any-return]

    server = MCPServer(
        name="ipl-warehouse",
        instructions=(
            "Read-only access to an IPL cricket warehouse (2008-2026, ball-by-ball data from Cricsheet). "
            "Call describe_schema first. Player names use Cricsheet format, e.g. 'V Kohli'. "
            "Compute rates as ratios of sums."
        ),
    )

    @server.tool(annotations=READ_ONLY)
    def describe_schema() -> str:
        """Return the tables and columns available in the MARTS schema."""
        return SCHEMA

    @server.tool(annotations=READ_ONLY)
    def run_query(sql: str) -> dict[str, Any]:
        """Run one read-only SELECT/WITH query against the MARTS schema. Returns up to 200 rows."""
        try:
            result = get_backend().run(sql)
        except Exception as exc:
            # ToolError text is shown to the calling model, so it can fix its query.
            raise ToolError(f"{type(exc).__name__}: {str(exc)[:600]}") from exc
        return {"columns": result.columns, "rows": result.as_dicts(), "truncated": result.truncated}

    @server.tool(annotations=READ_ONLY)
    def ask_ipl(question: str) -> dict[str, Any]:
        """Answer a question about IPL stats in plain English. Writes and runs SQL, retrying on errors."""
        from .factory import build_agent
        from .prompts import DEFAULT_PROMPT_VERSION

        agent = build_agent(settings, DEFAULT_PROMPT_VERSION, backend=get_backend(), use_router=True)
        out = agent.ask(question)
        return {
            "answer": out.answer,
            "sql": out.sql,
            "rows": out.result.as_dicts()[:50] if out.result else [],
            "retries": out.retries,
            "cost_usd": round(out.usage.cost_usd, 5),
        }

    return server


def main() -> None:
    build_server().run("stdio")
