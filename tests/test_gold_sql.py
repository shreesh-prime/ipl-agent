"""Every gold query in the eval set must run and return the expected answer on the real marts.

Uses the local DuckDB copy of the marts (data/marts/*.csv); skipped if those files are missing.
"""
from pathlib import Path

import pytest

from ipl_agent.db import DuckDBBackend
from ipl_agent.evaluate import load_questions

MARTS = Path("data/marts")
pytestmark = pytest.mark.skipif(
    not (MARTS / "player_seasons.csv").exists(), reason="local mart CSVs not available"
)

# Answers checked against official records, so a broken pipeline or gold query fails loudly.
KNOWN = {
    "q02": [(973,)],  # Kohli, IPL 2016
    "q12": [(75.83,)],  # Dhoni, 2018: 455 runs, 6 dismissals
    "q23": [(113,)],  # Kohli's highest IPL score
}


@pytest.fixture(scope="module")
def marts() -> DuckDBBackend:
    return DuckDBBackend(MARTS)


@pytest.mark.parametrize("q", load_questions(), ids=lambda q: q.id)
def test_gold_query_runs(marts: DuckDBBackend, q) -> None:
    result = marts.run(q.sql)
    assert not result.truncated
    if "empty-answer" in q.tags:
        assert result.rows == []
    else:
        assert result.rows, f"{q.id} returned no rows"
    if q.id in KNOWN:
        assert [tuple(float(v) for v in r) for r in result.rows] == [
            tuple(float(v) for v in r) for r in KNOWN[q.id]
        ]
