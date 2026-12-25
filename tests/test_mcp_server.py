"""The MCP server's tools, called the way an MCP client would call them."""
import asyncio
import json

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from ipl_agent.mcp_server import build_server


def _text(result) -> str:
    return "".join(getattr(c, "text", "") for c in result.content)


def test_lists_read_only_tools(backend) -> None:
    server = build_server(backend=backend)
    tools = {t.name: t for t in asyncio.run(server.list_tools())}
    assert set(tools) == {"describe_schema", "run_query", "ask_ipl"}
    assert all(t.annotations.read_only_hint for t in tools.values())


def test_run_query_returns_rows(backend) -> None:
    server = build_server(backend=backend)
    result = asyncio.run(
        server.call_tool("run_query", {"sql": "SELECT BOWLER, WICKETS FROM MARTS.BOWLER_PHASE_STATS ORDER BY WICKETS DESC"})
    )
    assert not result.is_error
    payload = json.loads(_text(result))
    assert payload["rows"][0] == {"BOWLER": "SP Narine", "WICKETS": 9}


def test_run_query_refuses_writes_with_a_readable_error(backend) -> None:
    server = build_server(backend=backend)
    with pytest.raises(ToolError, match="Only SELECT"):
        asyncio.run(server.call_tool("run_query", {"sql": "DROP TABLE MARTS.BOWLER_PHASE_STATS"}))


def test_run_query_passes_database_errors_back(backend) -> None:
    server = build_server(backend=backend)
    with pytest.raises(ToolError, match="NOT_A_COLUMN"):
        asyncio.run(server.call_tool("run_query", {"sql": "SELECT NOT_A_COLUMN FROM MARTS.BOWLER_PHASE_STATS"}))
