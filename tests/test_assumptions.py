"""Stated assumptions (prompt v7) and scoring of questions with more than one fair reading."""
from ipl_agent.evaluate import Question, evaluate
from ipl_agent.graph import Agent, extract_assumptions
from ipl_agent.prompts import ASSUMPTION_PROMPTS, SQL_PROMPTS

TOTAL = "SELECT SUM(RUNS) AS RUNS FROM MARTS.BATTER_PHASE_STATS WHERE BATTER = 'V Kohli'"
PER_SEASON = ("SELECT SEASON, SUM(RUNS) AS RUNS FROM MARTS.BATTER_PHASE_STATS "
              "WHERE BATTER = 'V Kohli' GROUP BY SEASON")
BAD = "SELECT SUM(RUN_TOTAL) FROM MARTS.BATTER_PHASE_STATS"


def test_extract_assumptions() -> None:
    text = "<assumptions>\n  Reading 'gap' as   the difference.\n</assumptions>\n<sql>SELECT 1</sql>"
    assert extract_assumptions(text) == "Reading 'gap' as the difference."
    assert extract_assumptions("<sql>SELECT 1</sql>") == ""


def test_v7_prompt_asks_for_assumptions_and_v5_does_not() -> None:
    assert "<assumptions>" in SQL_PROMPTS["v7"]
    assert "<assumptions>" not in SQL_PROMPTS["v5"]
    assert ASSUMPTION_PROMPTS == {"v7"}


def test_agent_keeps_the_first_stated_reading_through_a_repair(backend, fake_llm_factory) -> None:
    llm = fake_llm_factory([
        f"<assumptions>One figure per season.</assumptions><sql>{BAD}</sql>",
        f"<sql>{PER_SEASON}</sql>",  # the repair reply doesn't repeat the reading
        "Kohli scored 973 in 2016 and 170 in 2017.",
    ])
    out = Agent(llm, backend, prompt_version="v7").ask("Kohli's runs in his seasons?")
    assert out.retries == 1
    assert out.assumptions == "One figure per season."


def test_clear_question_has_no_assumption(backend, fake_llm_factory) -> None:
    llm = fake_llm_factory([f"<sql>{TOTAL}</sql>", "1143 runs."])
    out = Agent(llm, backend, prompt_version="v7").ask("Kohli's total runs?")
    assert out.assumptions == ""


def test_any_accepted_reading_counts_and_assumption_rates_are_reported(backend, fake_llm_factory) -> None:
    questions = [
        Question(id="a1", question="Kohli's runs in his seasons?", sql=TOTAL,
                 tags=("ambiguous",), alt_sql=(PER_SEASON,)),
        Question(id="c1", question="Kohli's total runs?", sql=TOTAL),
    ]
    llm = fake_llm_factory([
        f"<assumptions>One figure per season.</assumptions><sql>{PER_SEASON}</sql>",  # alternate reading
        f"<sql>{TOTAL}</sql>",
    ])
    agent = Agent(llm, backend, prompt_version="v7", explain=False)
    results, summary = evaluate(agent, backend, questions, progress=False)
    assert [r.correct for r in results] == [True, True]
    assert results[0].ambiguous and results[0].assumptions == "One figure per season."
    assert summary["ambiguous_n"] == 1
    assert summary["assumption_rate_ambiguous"] == 1.0
    assert summary["assumption_rate_clear"] == 0.0
