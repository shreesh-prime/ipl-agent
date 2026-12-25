"""Shared test fixtures: a tiny in-memory warehouse and a scripted fake LLM.

None of the tests call Snowflake or the Anthropic API.
"""
from __future__ import annotations

import datetime as dt
from typing import Any

import pytest

from ipl_agent.db import DuckDBBackend
from ipl_agent.llm import LLMResponse, Usage

BATTER_COLS = ["SEASON", "BATTER", "PHASE", "BALLS_FACED", "RUNS", "DOT_BALLS", "BOUNDARIES", "DISMISSALS"]
BOWLER_COLS = ["SEASON", "BOWLER", "PHASE", "LEGAL_BALLS", "RUNS_CONCEDED", "DOT_BALLS", "WICKETS"]
PLAYER_COLS = ["SEASON", "TEAM", "PLAYER", "MATCHES"]


@pytest.fixture
def backend() -> DuckDBBackend:
    return DuckDBBackend.from_tables(
        {
            "batter_phase_stats": (
                BATTER_COLS,
                [
                    (2016, "V Kohli", "Powerplay", 200, 260, 60, 40, 3),
                    (2016, "V Kohli", "Middle", 300, 420, 70, 45, 2),
                    (2016, "V Kohli", "Death", 120, 293, 20, 35, 2),
                    (2016, "AB de Villiers", "Death", 100, 230, 18, 30, 3),
                    (2017, "V Kohli", "Middle", 150, 170, 50, 15, 4),
                ],
            ),
            "bowler_phase_stats": (
                BOWLER_COLS,
                [
                    (2016, "JJ Bumrah", "Death", 120, 140, 50, 8),
                    (2016, "SP Narine", "Middle", 200, 190, 90, 9),
                ],
            ),
            "batter_form": (
                ["MATCH_ID", "MATCH_DATE", "BATTER", "RUNS", "BALLS", "ROLLING_SR_5"],
                [
                    ("980901", dt.date(2016, 5, 18), "V Kohli", 113, 50, 165.2),
                    ("980905", dt.date(2016, 5, 22), "V Kohli", 54, 51, 158.4),
                    ("980905", dt.date(2016, 5, 22), "AB de Villiers", 79, 47, 170.0),
                ],
            ),
            "player_seasons": (
                PLAYER_COLS,
                [
                    (2016, "Royal Challengers Bangalore", "V Kohli", 16),
                    (2016, "Royal Challengers Bangalore", "AB de Villiers", 16),
                    (2016, "Mumbai Indians", "JJ Bumrah", 14),
                    (2016, "Kolkata Knight Riders", "SP Narine", 13),
                    (2010, "Mumbai Indians", "T Kohli", 2),
                ],
            ),
        }
    )


class FakeLLM:
    """Returns scripted replies in order and records what it was sent."""

    model = "claude-sonnet-5-6"

    def __init__(self, replies: list[str], stop_reasons: list[str] | None = None) -> None:
        self.replies = list(replies)
        self.stop_reasons = list(stop_reasons or [])
        self.calls: list[dict[str, Any]] = []

    def complete(self, system: str, messages: list[dict[str, Any]], max_tokens: int = 1024) -> LLMResponse:
        self.calls.append({"system": system, "messages": messages})
        if not self.replies:
            raise AssertionError("FakeLLM ran out of scripted replies")
        usage = Usage(input_tokens=1000, output_tokens=100, calls=1, cost_usd=0.003)
        stop = self.stop_reasons.pop(0) if self.stop_reasons else "end_turn"
        return LLMResponse(text=self.replies.pop(0), usage=usage, stop_reason=stop)


@pytest.fixture
def fake_llm_factory() -> type[FakeLLM]:
    return FakeLLM
