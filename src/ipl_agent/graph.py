"""The agent as a LangGraph state machine.

    classify --DATA----> resolve_players -> retrieve -> generate_sql -> run_sql --ok--> explain -> END
       |                                                    ^             |
       |                                                    +-error/empty-+  (up to max_attempts)
       +--CONCEPT-> answer_concept -> END   (answers from retrieved glossary passages)
       +--OTHER---> decline -> END

classify only runs when the router is on (the chat app); the eval sends every question down the
DATA path. resolve_players runs for prompt v4+, retrieve for v5+. A failed or empty query sends
the database's error message, or a note that nothing came back, to the model to repair its query.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .db import Backend, QueryResult
from .llm import LLM, Usage
from .names import NameIndex
from .prompts import (
    CONDENSE_SYSTEM,
    CONCEPT_SYSTEM,
    DECLINE_MESSAGE,
    DEFAULT_PROMPT_VERSION,
    EXPLAIN_SYSTEM,
    EXPLAIN_TEMPLATE,
    NAME_LOOKUP_PROMPTS,
    REPAIR_TEMPLATE,
    RETRIEVAL_PROMPTS,
    ROUTER_SYSTEM,
    SQL_PROMPTS,
)
from .rag import Knowledge, format_examples, format_passages


class Attempt(TypedDict):
    sql: str
    problem: str | None  # error text, "returned 0 rows", or None if it worked


class Turn(TypedDict):
    question: str
    answer: str


class AgentState(TypedDict, total=False):
    question: str
    history: list[Turn]
    route: str
    name_hint: str
    examples_block: str
    retrieved_examples: list[str]
    sources: list[str]
    sql: str
    assumptions: str
    result: QueryResult | None
    problem: str | None
    attempts: list[Attempt]
    empty_retries: int
    answer: str
    usage: Usage


@dataclass
class AgentResult:
    question: str
    sql: str
    result: QueryResult | None
    answer: str
    attempts: list[Attempt]
    usage: Usage
    latency_s: float
    succeeded: bool = field(default=False)
    route: str = "DATA"
    retrieved_examples: list[str] = field(default_factory=list)  # questions of the examples used
    sources: list[str] = field(default_factory=list)  # glossary passages cited (CONCEPT answers)
    assumptions: str = ""  # how the agent read a question with more than one fair reading (v7+)
    standalone: str = ""  # the follow-up rewritten as a self-contained question

    @property
    def retries(self) -> int:
        return max(len(self.attempts) - 1, 0)


def is_empty(result: QueryResult) -> bool:
    """True for 0 rows, or rows that are entirely NULL (SUM over no matches returns one NULL row)."""
    return all(all(v is None for v in row) for row in result.rows)


def extract_assumptions(text: str) -> str:
    """The model's stated reading of an ambiguous question, or '' when it gave none."""
    m = re.search(r"<assumptions>(.*?)</assumptions>", text, re.DOTALL | re.IGNORECASE)
    return " ".join(m.group(1).split()) if m else ""


def extract_sql(text: str) -> str:
    """Pull the query out of <sql> tags, falling back to a ```sql fence."""
    m = re.search(r"<sql>(.*?)</sql>", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


class Agent:
    def __init__(
        self,
        llm: LLM,
        backend: Backend,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        max_attempts: int = 3,
        explain: bool = True,
        knowledge: Knowledge | None = None,
        k_examples: int = 3,
        use_router: bool = False,
        router_llm: LLM | None = None,
        answer_llm: LLM | None = None,
    ) -> None:
        if prompt_version not in SQL_PROMPTS:
            raise ValueError(f"Unknown prompt version {prompt_version!r}; have {sorted(SQL_PROMPTS)}")
        if (prompt_version in RETRIEVAL_PROMPTS or use_router) and knowledge is None:
            knowledge = Knowledge.build("bm25")  # keyword retrieval needs no API key
        self.llm = llm
        self.backend = backend
        self.prompt_version = prompt_version
        self.system = SQL_PROMPTS[prompt_version]
        self.max_attempts = max_attempts
        self.explain = explain
        self.resolve_names = prompt_version in NAME_LOOKUP_PROMPTS
        self.use_retrieval = prompt_version in RETRIEVAL_PROMPTS
        self.knowledge = knowledge
        self.k_examples = k_examples
        self.use_router = use_router
        self.router_llm = router_llm or llm  # a cheaper model can do the routing
        self.answer_llm = answer_llm or llm  # ...and write the prose (explain and definition answers)
        self._names: NameIndex | None = None
        self.graph = self._build()

    # ---- nodes -------------------------------------------------------------

    def _condense(self, state: AgentState) -> AgentState:
        convo = "\n".join(f"User: {t['question']}\nAssistant: {t['answer']}" for t in state["history"][-4:])
        prompt = f"{convo}\n\nLatest message: {state['question']}"
        resp = self.router_llm.complete(CONDENSE_SYSTEM, [{"role": "user", "content": prompt}], max_tokens=200)
        state["usage"].add(resp.usage)
        return {"question": resp.text.strip() or state["question"], "usage": state["usage"]}

    def _classify(self, state: AgentState) -> AgentState:
        resp = self.router_llm.complete(
            ROUTER_SYSTEM, [{"role": "user", "content": state["question"]}], max_tokens=200
        )
        state["usage"].add(resp.usage)
        word = (re.findall(r"[A-Za-z]+", resp.text.upper()) or ["DATA"])[0]
        return {"route": word if word in {"DATA", "CONCEPT", "OTHER"} else "DATA", "usage": state["usage"]}

    def _answer_concept(self, state: AgentState) -> AgentState:
        assert self.knowledge is not None
        hits = self.knowledge.glossary.search(state["question"], k=3)
        prompt = f"Passages:\n\n{format_passages(hits)}\n\nQuestion: {state['question']}"
        resp = self.answer_llm.complete(CONCEPT_SYSTEM, [{"role": "user", "content": prompt}], max_tokens=1024)
        state["usage"].add(resp.usage)
        return {
            "answer": resp.text.strip(),
            "sources": [h.doc.meta["source"] for h in hits],
            "usage": state["usage"],
        }

    def _decline(self, state: AgentState) -> AgentState:
        return {"answer": DECLINE_MESSAGE}

    def _retrieve(self, state: AgentState) -> AgentState:
        if not self.use_retrieval:
            return {"examples_block": "", "retrieved_examples": []}
        assert self.knowledge is not None
        hits = self.knowledge.examples.search(state["question"], k=self.k_examples)
        return {
            "examples_block": format_examples(hits),
            "retrieved_examples": [h.doc.text for h in hits],
        }

    def _resolve_players(self, state: AgentState) -> AgentState:
        if not self.resolve_names:
            return {"name_hint": ""}
        if self._names is None:
            self._names = NameIndex.from_backend(self.backend)  # built once, reused for every question
        return {"name_hint": self._names.hint(state["question"])}

    def _generate_sql(self, state: AgentState) -> AgentState:
        first = state["question"]
        if state.get("name_hint"):
            first = f"{first}\n\n{state['name_hint']}"
        if state.get("examples_block"):
            first = f"{first}\n\nSimilar questions that were answered correctly:\n\n{state['examples_block']}"
        messages: list[dict[str, Any]] = [{"role": "user", "content": first}]
        for att in state.get("attempts", []):
            messages.append({"role": "assistant", "content": f"<sql>\n{att['sql']}\n</sql>"})
            messages.append(
                {"role": "user", "content": REPAIR_TEMPLATE.format(sql=att["sql"], problem=att["problem"])}
            )
        resp = self.llm.complete(self.system, messages, max_tokens=2048)
        state["usage"].add(resp.usage)
        out: AgentState = {"sql": extract_sql(resp.text), "usage": state["usage"]}
        if not state.get("attempts"):
            # Repairs don't re-state the reading, so keep the one from the first answer.
            out["assumptions"] = extract_assumptions(resp.text)
        return out

    def _run_sql(self, state: AgentState) -> AgentState:
        sql = state["sql"]
        attempts = list(state.get("attempts", []))
        try:
            result = self.backend.run(sql)
        except Exception as exc:  # database errors and guard rejections both go back to the model
            problem = f"{type(exc).__name__}: {str(exc)[:600]}"
            attempts.append({"sql": sql, "problem": problem})
            return {"result": None, "problem": problem, "attempts": attempts}
        if is_empty(result):
            problem = (
                "The query ran but returned no data (0 rows, or only NULLs, which is what an aggregate "
                "over zero matching rows gives). Check "
                + ("player names against the list provided, " if self.resolve_names
                   else "name spellings (Cricsheet format, use ILIKE), ")
                + "PHASE values ('Powerplay', 'Middle', 'Death'), seasons, and HAVING thresholds."
            )
            attempts.append({"sql": sql, "problem": problem})
            return {"result": result, "problem": problem, "attempts": attempts}
        attempts.append({"sql": sql, "problem": None})
        return {"result": result, "problem": None, "attempts": attempts}

    def _route(self, state: AgentState) -> str:
        problem = state.get("problem")
        if problem is None:
            return "explain"
        out_of_attempts = len(state["attempts"]) >= self.max_attempts
        is_empty = state.get("result") is not None
        if is_empty:
            # Retry an empty result once; after that, accept that 0 rows may be the real answer.
            if state.get("empty_retries", 0) >= 1 or out_of_attempts:
                return "explain"
            return "retry"
        return "give_up" if out_of_attempts else "retry"

    def _bump_empty(self, state: AgentState) -> AgentState:
        # Conditional edges can't write state, so count empty retries here.
        if state.get("result") is not None and state.get("problem"):
            return {"empty_retries": state.get("empty_retries", 0) + 1}
        return {}

    def _explain(self, state: AgentState) -> AgentState:
        result = state["result"]
        assert result is not None
        if not self.explain:
            return {"answer": ""}
        prompt = EXPLAIN_TEMPLATE.format(
            question=state["question"], sql=state["sql"], results=result.as_text(max_rows=50)
        )
        resp = self.answer_llm.complete(EXPLAIN_SYSTEM, [{"role": "user", "content": prompt}], max_tokens=1024)
        state["usage"].add(resp.usage)
        return {"answer": resp.text.strip(), "usage": state["usage"]}

    def _give_up(self, state: AgentState) -> AgentState:
        return {
            "answer": f"I couldn't write a working query after {len(state['attempts'])} attempts. "
            f"Last problem: {state.get('problem')}"
        }

    # ---- graph -------------------------------------------------------------

    def _build(self) -> Any:
        g = StateGraph(AgentState)
        g.add_node("condense", self._condense)
        g.add_node("classify", self._classify)
        g.add_node("answer_concept", self._answer_concept)
        g.add_node("decline", self._decline)
        g.add_node("retrieve", self._retrieve)
        g.add_node("resolve_players", self._resolve_players)
        g.add_node("generate_sql", self._generate_sql)
        g.add_node("run_sql", self._run_sql)
        g.add_node("bump_empty", self._bump_empty)
        g.add_node("explain", self._explain)
        g.add_node("give_up", self._give_up)
        entry = "classify" if self.use_router else "resolve_players"
        g.add_conditional_edges(START, lambda st: "condense" if st.get("history") else entry,
                                {"condense": "condense", entry: entry})
        g.add_edge("condense", entry)
        if self.use_router:
            g.add_conditional_edges(
                "classify",
                lambda st: st.get("route", "DATA"),
                {"DATA": "resolve_players", "CONCEPT": "answer_concept", "OTHER": "decline"},
            )
        g.add_edge("resolve_players", "retrieve")
        g.add_edge("retrieve", "generate_sql")
        g.add_edge("answer_concept", END)
        g.add_edge("decline", END)
        g.add_edge("generate_sql", "run_sql")
        g.add_conditional_edges(
            "run_sql", self._route, {"retry": "bump_empty", "explain": "explain", "give_up": "give_up"}
        )
        g.add_edge("bump_empty", "generate_sql")
        g.add_edge("explain", END)
        g.add_edge("give_up", END)
        return g.compile()

    def ask(self, question: str, history: list[Turn] | None = None) -> AgentResult:
        start = time.perf_counter()
        final = self.graph.invoke(
            {"question": question, "history": history or [], "attempts": [], "empty_retries": 0, "usage": Usage()},
            {"recursion_limit": 4 * self.max_attempts + 12},
        )
        result = final.get("result")
        return AgentResult(
            question=question,
            sql=final.get("sql", ""),
            result=result,
            answer=final.get("answer", ""),
            attempts=final.get("attempts", []),
            usage=final["usage"],
            latency_s=time.perf_counter() - start,
            succeeded=result is not None,  # the final query ran (0 rows can be a real answer)
            route=final.get("route", "DATA"),
            retrieved_examples=final.get("retrieved_examples", []),
            sources=final.get("sources", []),
            assumptions=final.get("assumptions", ""),
            standalone=final["question"] if final["question"] != question else "",
        )
