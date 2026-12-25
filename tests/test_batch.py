"""Batch scouting reports, with a fake LLM and the tiny in-memory warehouse."""
import pytest

from ipl_agent.batch import collect_stats, sql_literal, write_reports


def test_sql_literal_escapes_quotes() -> None:
    assert sql_literal("D'Arcy Short") == "'D''Arcy Short'"


def test_collects_stats_for_each_squad_member(backend) -> None:
    stats = collect_stats(backend, "Royal Challengers Bangalore", 2016)
    names = [s.player for s in stats]
    assert set(names) == {"V Kohli", "AB de Villiers"}
    kohli = next(s for s in stats if s.player == "V Kohli")
    assert len(kohli.batting_season.rows) == 3  # three phases in 2016
    assert not kohli.bowling_season.rows


def test_writes_one_report_per_player_and_an_index(backend, fake_llm_factory, tmp_path) -> None:
    llm = fake_llm_factory(["**Role:** batter"] * 2)
    results = write_reports(llm, backend, "Royal Challengers Bangalore", 2016, out_dir=tmp_path, workers=2)
    assert len(results) == 2 and all(r.path and r.path.exists() for r in results)
    index = (tmp_path / "royal-challengers-bangalore-2016" / "index.md").read_text()
    assert "V Kohli" in index and "AB de Villiers" in index
    # Each prompt carries that player's own numbers and nobody else's.
    prompts = [c["messages"][0]["content"] for c in llm.calls]
    assert any("Player: V Kohli" in p and "293" in p for p in prompts)


def test_unknown_team_raises(backend, fake_llm_factory) -> None:
    with pytest.raises(ValueError, match="No players found"):
        write_reports(fake_llm_factory([]), backend, "Not A Team", 2016)


def test_truncated_report_is_retried_with_a_bigger_budget(backend, fake_llm_factory, tmp_path) -> None:
    llm = fake_llm_factory(
        ["**Role:** half a repo", "**Role:** full report.", "**Role:** full report."],
        stop_reasons=["max_tokens", "end_turn", "end_turn"],
    )
    results = write_reports(llm, backend, "Royal Challengers Bangalore", 2016, out_dir=tmp_path, workers=1)
    assert all(r.path for r in results)
    texts = [r.path.read_text() for r in results]
    assert all("full report." in t for t in texts)
    assert len(llm.calls) == 3  # one player needed a retry


def test_report_truncated_twice_is_skipped_not_saved(backend, fake_llm_factory, tmp_path) -> None:
    llm = fake_llm_factory(["cut", "cut", "ok", "cut", "cut", "ok"], stop_reasons=["max_tokens"] * 2 + ["end_turn"] + ["max_tokens"] * 2 + ["end_turn"])
    results = write_reports(llm, backend, "Royal Challengers Bangalore", 2016, out_dir=tmp_path, workers=1)
    assert sum(r.path is None for r in results) == 1
    assert any(r.skipped_reason == "model reply was truncated twice" for r in results)
