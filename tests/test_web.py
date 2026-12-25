"""The web API, with a scripted model and the tiny in-memory warehouse."""
from fastapi.testclient import TestClient

from ipl_agent.graph import Agent
from ipl_agent.web import Limits, create_app

KOHLI_SQL = "<sql>SELECT SUM(RUNS) AS RUNS FROM MARTS.BATTER_PHASE_STATS WHERE BATTER = 'V Kohli' AND SEASON = 2016</sql>"


def client(agent: Agent, limits: Limits | None = None) -> TestClient:
    return TestClient(create_app(agent=agent, limits=limits or Limits(per_hour=100, daily_budget_usd=10)))


def test_page_and_health_load(backend, fake_llm_factory) -> None:
    c = client(Agent(fake_llm_factory([]), backend, use_router=True))
    assert "IPL Stats" in c.get("/").text
    assert c.get("/api/health").json()["status"] == "ok"
    assert len(c.get("/api/suggestions").json()) >= 4


def test_ask_returns_sql_rows_and_cost(backend, fake_llm_factory) -> None:
    llm = fake_llm_factory(["DATA", KOHLI_SQL, "Kohli scored 973 runs in 2016."])
    body = client(Agent(llm, backend, use_router=True)).post("/api/ask", json={"question": "Kohli runs in 2016?"}).json()
    assert body["route"] == "DATA" and body["rows"] == [[973]] and body["columns"] == ["RUNS"]
    assert "V Kohli" in body["sql"] and body["cost_usd"] > 0
    assert len(body["retrieved_examples"]) == 3  # v5 default: examples were retrieved


def test_concept_answer_has_sources_and_no_sql(backend, fake_llm_factory) -> None:
    llm = fake_llm_factory(["CONCEPT", "Runs per over."])
    body = client(Agent(llm, backend, use_router=True)).post("/api/ask", json={"question": "What is economy?"}).json()
    assert body["route"] == "CONCEPT" and body["sql"] == "" and body["sources"]


def test_rejects_empty_and_overlong_questions(backend, fake_llm_factory) -> None:
    c = client(Agent(fake_llm_factory([]), backend, use_router=True))
    assert c.post("/api/ask", json={"question": "hi"}).status_code == 422
    assert c.post("/api/ask", json={"question": "x" * 301}).status_code == 422


def test_per_visitor_hourly_limit(backend, fake_llm_factory) -> None:
    llm = fake_llm_factory(["OTHER"] * 3)
    c = client(Agent(llm, backend, use_router=True), Limits(per_hour=2, daily_budget_usd=10))
    codes = [c.post("/api/ask", json={"question": "write a poem"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_daily_budget_stops_model_calls(backend, fake_llm_factory) -> None:
    llm = fake_llm_factory(["OTHER"])  # each fake call costs $0.003
    limits = Limits(per_hour=100, daily_budget_usd=0.002)
    c = client(Agent(llm, backend, use_router=True), limits)
    assert c.post("/api/ask", json={"question": "write a poem"}).status_code == 200
    second = c.post("/api/ask", json={"question": "write a poem"})
    assert second.status_code == 429 and "budget" in second.json()["detail"]
    assert len(llm.calls) == 1  # the refused request never reached the model


def test_stated_assumption_is_returned(backend, fake_llm_factory) -> None:
    llm = fake_llm_factory(["DATA", "<assumptions>Counting 2016 only.</assumptions>" + KOHLI_SQL, "973 runs."])
    agent = Agent(llm, backend, prompt_version="v7", use_router=True)
    body = client(agent).post("/api/ask", json={"question": "Kohli runs in his best year?"}).json()
    assert body["assumptions"] == "Counting 2016 only."


def test_visitor_is_the_address_the_load_balancer_saw() -> None:
    from starlette.requests import Request

    from ipl_agent.web import _visitor

    def req(fwd: str) -> Request:
        return Request({"type": "http", "headers": [(b"x-forwarded-for", fwd.encode())], "client": ("10.0.0.5", 1)})

    # A client can put anything at the front; the load balancer's entry is last.
    assert _visitor(req("1.2.3.4, 203.0.113.9")) == "203.0.113.9"
    assert _visitor(req("203.0.113.9")) == "203.0.113.9"


def test_follow_up_uses_history(backend, fake_llm_factory) -> None:
    llm = fake_llm_factory(["How many runs did Kohli score in 2016?", "DATA", KOHLI_SQL, "973 runs."])
    body = client(Agent(llm, backend, use_router=True)).post("/api/ask", json={
        "question": "what about 2016?",
        "history": [{"question": "Kohli runs in 2017?", "answer": "170 runs."}],
    }).json()
    assert body["standalone"] == "How many runs did Kohli score in 2016?" and body["rows"] == [[973]]
