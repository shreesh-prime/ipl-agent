"""Batch mode: write a scouting report for every player in a team's squad for one season.

Design choice: the stats for each report come from fixed, hand-written SQL, not
from the text-to-SQL agent. The model only writes prose from numbers it is given.
That makes batch runs deterministic, cheap, and impossible to derail with a bad
generated query; the agent is for open-ended questions, this is for a known report.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .db import Backend, QueryResult
from .llm import LLM, Usage

SCOUT_SYSTEM = """You are a cricket analyst writing short scouting reports for an IPL coaching staff.
Use only the numbers provided. Do not invent statistics or mention matches not in the data.
Structure:
**Role:** one line (e.g. top-order batter, death bowler, all-rounder).
**Strengths:** two or three bullets, each tied to a number.
**Weaknesses:** one or two bullets, each tied to a number.
**Plan:** one sentence on how an opponent should approach this player.
Treat fewer than 30 balls in a phase as a small sample and say so instead of drawing conclusions.
Keep it under 170 words."""


def sql_literal(value: str) -> str:
    """Quote a value as a SQL string literal (doubling single quotes)."""
    return "'" + value.replace("'", "''") + "'"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


@dataclass
class PlayerStats:
    player: str
    matches: int
    batting_season: QueryResult
    batting_career: QueryResult
    bowling_season: QueryResult
    bowling_career: QueryResult
    recent_form: QueryResult

    @property
    def has_data(self) -> bool:
        return bool(self.batting_season.rows or self.bowling_season.rows)

    def as_prompt(self, team: str, season: int) -> str:
        return f"""Player: {self.player} ({team}, {season}, {self.matches} matches)

Batting in {season} by phase:
{self.batting_season.as_text()}

Batting, career by phase (all seasons up to and including {season}):
{self.batting_career.as_text()}

Bowling in {season} by phase:
{self.bowling_season.as_text()}

Bowling, career by phase (up to and including {season}):
{self.bowling_career.as_text()}

Last five innings of {season} (runs, balls, rolling 5-innings strike rate):
{self.recent_form.as_text()}"""


def _batting(backend: Backend, player: str, season_filter: str) -> QueryResult:
    return backend.run(f"""
        SELECT PHASE, SUM(BALLS_FACED) AS BALLS, SUM(RUNS) AS RUNS,
               ROUND(100.0 * SUM(RUNS) / NULLIF(SUM(BALLS_FACED), 0), 1) AS STRIKE_RATE,
               ROUND(100.0 * SUM(DOT_BALLS) / NULLIF(SUM(BALLS_FACED), 0), 1) AS DOT_PCT,
               ROUND(100.0 * SUM(BOUNDARIES) / NULLIF(SUM(BALLS_FACED), 0), 1) AS BOUNDARY_PCT,
               SUM(DISMISSALS) AS OUTS
        FROM MARTS.BATTER_PHASE_STATS
        WHERE BATTER = {sql_literal(player)} AND {season_filter}
        GROUP BY PHASE ORDER BY PHASE""")


def _bowling(backend: Backend, player: str, season_filter: str) -> QueryResult:
    return backend.run(f"""
        SELECT PHASE, SUM(LEGAL_BALLS) AS BALLS, SUM(WICKETS) AS WICKETS,
               ROUND(6.0 * SUM(RUNS_CONCEDED) / NULLIF(SUM(LEGAL_BALLS), 0), 2) AS ECONOMY,
               ROUND(100.0 * SUM(DOT_BALLS) / NULLIF(SUM(LEGAL_BALLS), 0), 1) AS DOT_PCT
        FROM MARTS.BOWLER_PHASE_STATS
        WHERE BOWLER = {sql_literal(player)} AND {season_filter}
        GROUP BY PHASE ORDER BY PHASE""")


def collect_stats(backend: Backend, team: str, season: int) -> list[PlayerStats]:
    """Run the fixed queries for every player in the squad (sequentially: one DB connection)."""
    roster = backend.run(f"""
        SELECT PLAYER, MATCHES FROM MARTS.PLAYER_SEASONS
        WHERE TEAM = {sql_literal(team)} AND SEASON = {int(season)}
        ORDER BY MATCHES DESC, PLAYER""")
    if not roster.rows:
        raise ValueError(f"No players found for {team!r} in {season}. Check the exact team name.")
    stats = []
    for player, matches in roster.rows:
        this_season = f"SEASON = {int(season)}"
        to_date = f"SEASON <= {int(season)}"
        form = backend.run(f"""
            SELECT MATCH_DATE, RUNS, BALLS, ROUND(ROLLING_SR_5, 1) AS ROLLING_SR_5
            FROM MARTS.BATTER_FORM
            WHERE BATTER = {sql_literal(player)} AND YEAR(MATCH_DATE) = {int(season)}
            ORDER BY MATCH_DATE DESC LIMIT 5""")
        stats.append(
            PlayerStats(
                player=str(player),
                matches=int(matches),
                batting_season=_batting(backend, player, this_season),
                batting_career=_batting(backend, player, to_date),
                bowling_season=_bowling(backend, player, this_season),
                bowling_career=_bowling(backend, player, to_date),
                recent_form=form,
            )
        )
    return stats


@dataclass
class ReportResult:
    player: str
    path: Path | None
    usage: Usage
    skipped_reason: str | None = None


def write_reports(
    llm: LLM,
    backend: Backend,
    team: str,
    season: int,
    out_dir: str | Path = "reports",
    workers: int = 4,
) -> list[ReportResult]:
    stats = collect_stats(backend, team, season)
    folder = Path(out_dir) / f"{slug(team)}-{season}"
    folder.mkdir(parents=True, exist_ok=True)

    def one(ps: PlayerStats) -> ReportResult:
        if not ps.has_data:
            return ReportResult(ps.player, None, Usage(), "no batting or bowling data that season")
        messages = [{"role": "user", "content": ps.as_prompt(team, season)}]
        usage = Usage()
        # A first run used max_tokens=500 and every report came back cut off mid-sentence, because
        # the token budget covers more than the visible text. So check stop_reason, and if a reply
        # is truncated, retry once with a bigger budget rather than saving half a report.
        for budget in (2000, 4000):
            resp = llm.complete(SCOUT_SYSTEM, messages, max_tokens=budget)
            usage.add(resp.usage)
            if not resp.truncated:
                break
        else:
            return ReportResult(ps.player, None, usage, "model reply was truncated twice")
        path = folder / f"{slug(ps.player)}.md"
        path.write_text(f"# {ps.player}\n\n*{team}, {season} · {ps.matches} matches*\n\n{resp.text.strip()}\n")
        return ReportResult(ps.player, path, usage)

    # The model calls are the slow part, so run them in parallel. Database work already finished above.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, stats))

    total = Usage()
    lines = [f"# {team} scouting reports, {season}", "", "| Player | Matches | Report |", "|---|---|---|"]
    for ps, r in zip(stats, results):
        total.add(r.usage)
        link = f"[report]({r.path.name})" if r.path else f"skipped: {r.skipped_reason}"
        lines.append(f"| {ps.player} | {ps.matches} | {link} |")
    lines += ["", f"Generated with {llm.model}. Model cost: ${total.cost_usd:.4f} for {total.calls} reports."]
    (folder / "index.md").write_text("\n".join(lines) + "\n")
    return results
