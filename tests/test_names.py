"""The player lookup that runs before SQL generation (prompt v4)."""
from ipl_agent.graph import Agent
from ipl_agent.names import NameIndex, Player


def index() -> NameIndex:
    return NameIndex([
        Player("V Kohli", 270, 2008, 2026),
        Player("T Kohli", 4, 2008, 2010),
        Player("HH Pandya", 150, 2015, 2026),
        Player("KH Pandya", 140, 2016, 2026),
        Player("AB de Villiers", 184, 2008, 2021),
    ])


def test_surname_finds_every_player_who_shares_it() -> None:
    found = index().lookup("What is Kohli's strike rate in each phase?")
    assert [p.name for p in found["kohli"]] == ["V Kohli", "T Kohli"]  # most matches first


def test_ignores_question_words_initials_and_team_names() -> None:
    assert index().lookup("Who scored the most runs for Mumbai Indians in the death overs?") == {}
    assert "de" not in index().lookup("AB de Villiers")


def test_hint_lists_candidates_and_forbids_ilike() -> None:
    hint = index().hint("How many runs did Hardik Pandya score in 2024?")
    assert "'HH Pandya' (150 matches, 2015-2026)" in hint and "'KH Pandya'" in hint
    assert "Never use ILIKE" in hint
    assert index().hint("Which season had the most runs?") == ""


def test_v4_agent_sends_the_lookup_with_the_question(backend, fake_llm_factory) -> None:
    sql = "<sql>SELECT SUM(RUNS) FROM MARTS.BATTER_PHASE_STATS WHERE BATTER = 'V Kohli' AND SEASON = 2016</sql>"
    llm = fake_llm_factory([sql, "973."])
    Agent(llm, backend, prompt_version="v4").ask("How many runs did Kohli score in 2016?")
    first_message = llm.calls[0]["messages"][0]["content"]
    assert "'V Kohli'" in first_message and "'T Kohli'" in first_message


def test_v3_agent_does_not_run_the_lookup(backend, fake_llm_factory) -> None:
    sql = "<sql>SELECT SUM(RUNS) FROM MARTS.BATTER_PHASE_STATS WHERE BATTER = 'V Kohli' AND SEASON = 2016</sql>"
    llm = fake_llm_factory([sql, "973."])
    Agent(llm, backend, prompt_version="v3").ask("How many runs did Kohli score in 2016?")
    assert llm.calls[0]["messages"][0]["content"] == "How many runs did Kohli score in 2016?"
