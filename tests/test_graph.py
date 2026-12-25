"""The agent loop: success, self-correction after an error, empty results, and giving up."""
from ipl_agent.graph import Agent, extract_sql

GOOD = "<sql>SELECT SUM(RUNS) AS RUNS FROM MARTS.BATTER_PHASE_STATS WHERE BATTER = 'V Kohli' AND SEASON = 2016</sql>"
BAD_COLUMN = "<sql>SELECT SUM(RUN_TOTAL) FROM MARTS.BATTER_PHASE_STATS</sql>"
WRONG_NAME = "<sql>SELECT SUM(RUNS) FROM MARTS.BATTER_PHASE_STATS WHERE BATTER = 'Virat Kohli'</sql>"


def test_extract_sql_handles_tags_and_fences() -> None:
    assert extract_sql("blah <sql>SELECT 1</sql> blah") == "SELECT 1"
    assert extract_sql("```sql\nSELECT 2\n```") == "SELECT 2"


def test_answers_on_first_try(backend, fake_llm_factory) -> None:
    llm = fake_llm_factory([GOOD, "Kohli scored 973 runs in 2016."])
    out = Agent(llm, backend).ask("How many runs did Kohli score in 2016?")
    assert out.succeeded and out.retries == 0
    assert out.result is not None and out.result.rows == [(973,)]
    assert out.answer.startswith("Kohli scored 973")
    assert out.usage.calls == 2


def test_repairs_query_after_database_error(backend, fake_llm_factory) -> None:
    llm = fake_llm_factory([BAD_COLUMN, GOOD, "973 runs."])
    out = Agent(llm, backend).ask("How many runs did Kohli score in 2016?")
    assert out.succeeded and out.retries == 1
    assert out.result.rows == [(973,)]
    # The repair call must include the database error so the model can fix it.
    repair_msg = llm.calls[1]["messages"][-1]["content"]
    assert "RUN_TOTAL" in repair_msg and "Previous query" in repair_msg


def test_retries_once_on_empty_result(backend, fake_llm_factory) -> None:
    llm = fake_llm_factory([WRONG_NAME, GOOD, "973 runs."])
    out = Agent(llm, backend).ask("How many runs did Virat Kohli score in 2016?")
    # 'Virat Kohli' matches nothing, so SUM returns a single NULL row. That must count as empty.
    assert out.retries == 1
    assert "only NULLs" in llm.calls[1]["messages"][-1]["content"]
    assert out.result.rows == [(973,)]


def test_accepts_empty_after_one_retry(backend, fake_llm_factory) -> None:
    empty = "<sql>SELECT TEAM FROM MARTS.PLAYER_SEASONS WHERE PLAYER = 'JJ Bumrah' AND SEASON = 2023</sql>"
    llm = fake_llm_factory([empty, empty, "Bumrah doesn't appear in any 2023 squad."])
    out = Agent(llm, backend).ask("Which team did Bumrah play for in 2023?")
    assert out.succeeded and out.retries == 1
    assert out.result.rows == []
    assert "2023" in out.answer


def test_gives_up_after_max_attempts(backend, fake_llm_factory) -> None:
    llm = fake_llm_factory([BAD_COLUMN, BAD_COLUMN, BAD_COLUMN])
    out = Agent(llm, backend, max_attempts=3).ask("anything")
    assert not out.succeeded
    assert len(out.attempts) == 3
    assert "couldn't write a working query" in out.answer


def test_rejects_unsafe_sql_and_asks_for_a_fix(backend, fake_llm_factory) -> None:
    llm = fake_llm_factory(["<sql>DROP TABLE MARTS.BATTER_PHASE_STATS</sql>", GOOD, "973."])
    out = Agent(llm, backend).ask("How many runs did Kohli score in 2016?")
    assert out.succeeded and out.retries == 1
    assert "UnsafeSQLError" in out.attempts[0]["problem"]


def test_separate_answer_model_writes_the_prose(backend, fake_llm_factory) -> None:
    sql_llm = fake_llm_factory([GOOD])
    answer_llm = fake_llm_factory(["Kohli scored 973 runs in 2016."])
    out = Agent(sql_llm, backend, answer_llm=answer_llm).ask("How many runs did Kohli score in 2016?")
    assert out.answer.startswith("Kohli scored 973")
    assert len(sql_llm.calls) == 1 and len(answer_llm.calls) == 1


def test_follow_up_is_rewritten_before_answering(backend, fake_llm_factory) -> None:
    llm = fake_llm_factory(["How many runs did Kohli score in 2016?", GOOD, "973 runs."])
    history = [{"question": "How many runs did Kohli score in 2017?", "answer": "170 runs."}]
    out = Agent(llm, backend).ask("and in 2016?", history)
    assert out.standalone == "How many runs did Kohli score in 2016?"
    assert "Kohli score in 2017" in llm.calls[0]["messages"][0]["content"]
    assert out.question == "and in 2016?" and out.result.rows == [(973,)]


def test_no_rewrite_without_history(backend, fake_llm_factory) -> None:
    llm = fake_llm_factory([GOOD, "973 runs."])
    out = Agent(llm, backend).ask("How many runs did Kohli score in 2016?")
    assert out.standalone == "" and len(llm.calls) == 2
