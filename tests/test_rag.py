"""Retrieval (RAG), routing, and the concept-answer path."""
from pathlib import Path

from ipl_agent.graph import Agent, extract_sql
from ipl_agent.prompts import DECLINE_MESSAGE
from ipl_agent.rag import BM25Retriever, Doc, EmbeddingRetriever, Knowledge, load_examples, load_glossary

KOHLI_SQL = "<sql>SELECT SUM(RUNS) FROM MARTS.BATTER_PHASE_STATS WHERE BATTER = 'V Kohli' AND SEASON = 2016</sql>"


def test_knowledge_files_load() -> None:
    examples, glossary = load_examples(), load_glossary()
    assert len(examples) >= 40 and all("SELECT" in e.meta["sql"] for e in examples)
    assert any(g.meta["source"].endswith("Impact Player rule") for g in glossary)


def test_bm25_ranks_the_relevant_passage_first() -> None:
    r = BM25Retriever(load_glossary())
    assert r.search("What is the Impact Player rule?", k=1)[0].doc.meta["source"].endswith("Impact Player rule")
    assert r.search("how is economy rate calculated", k=1)[0].doc.id.startswith("metrics:economy")


def test_bm25_returns_nothing_for_unrelated_words() -> None:
    assert BM25Retriever(load_glossary()).search("zxqv blorp") == []


class FakeEmbedder:
    """Maps text to a vector of keyword counts, so similarity is predictable."""

    name = "fake"
    vocab = ["economy", "strike", "wickets", "runs"]

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [[t.lower().count(w) + 0.01 for w in self.vocab] for t in texts]


def test_embedding_retriever_caches_document_vectors(tmp_path: Path) -> None:
    docs = [Doc("a", "economy economy"), Doc("b", "strike rate runs"), Doc("c", "wickets")]
    emb = FakeEmbedder()
    r = EmbeddingRetriever(docs, emb, cache_dir=tmp_path)
    assert r.search("best economy", k=1)[0].doc.id == "a"
    calls_after_first = emb.calls
    EmbeddingRetriever(docs, emb, cache_dir=tmp_path)  # same docs: vectors come from the cache
    assert emb.calls == calls_after_first


def test_v5_puts_retrieved_examples_in_the_prompt(backend, fake_llm_factory) -> None:
    llm = fake_llm_factory([KOHLI_SQL, "973."])
    out = Agent(llm, backend, prompt_version="v5", knowledge=Knowledge.build("bm25")).ask(
        "How many runs did Kohli score in 2016?"
    )
    first = llm.calls[0]["messages"][0]["content"]
    assert "Similar questions that were answered correctly" in first
    assert len(out.retrieved_examples) == 3 and out.retrieved_examples[0] in first


def test_v4_has_no_retrieved_examples(backend, fake_llm_factory) -> None:
    llm = fake_llm_factory([KOHLI_SQL, "973."])
    Agent(llm, backend, prompt_version="v4").ask("How many runs did Kohli score in 2016?")
    assert "Similar questions" not in llm.calls[0]["messages"][0]["content"]


def test_plan_then_sql_is_parsed() -> None:
    text = "<plan>Use BATTER_PHASE_STATS, filter season.</plan>\n<sql>SELECT 1</sql>"
    assert extract_sql(text) == "SELECT 1"


def test_router_sends_concept_questions_to_the_glossary(backend, fake_llm_factory) -> None:
    llm = fake_llm_factory(["CONCEPT", "Economy is runs per over [Batting and bowling metrics › Economy rate (bowling)]."])
    out = Agent(llm, backend, use_router=True).ask("What does economy rate mean?")
    assert out.route == "CONCEPT" and out.sql == ""
    assert any("Economy rate" in s for s in out.sources)
    assert "Passages:" in llm.calls[1]["messages"][0]["content"]


def test_router_declines_unrelated_questions_without_a_second_call(backend, fake_llm_factory) -> None:
    llm = fake_llm_factory(["OTHER"])
    out = Agent(llm, backend, use_router=True).ask("Write me a poem about the ocean")
    assert out.route == "OTHER" and out.answer == DECLINE_MESSAGE
    assert len(llm.calls) == 1


def test_router_data_questions_take_the_sql_path(backend, fake_llm_factory) -> None:
    llm = fake_llm_factory(["DATA", KOHLI_SQL, "973."])
    out = Agent(llm, backend, use_router=True).ask("How many runs did Kohli score in 2016?")
    assert out.route == "DATA" and out.result.rows == [(973,)]


def test_unclear_router_reply_defaults_to_data(backend, fake_llm_factory) -> None:
    llm = fake_llm_factory(["hmm, probably stats", KOHLI_SQL, "973."])
    assert Agent(llm, backend, use_router=True).ask("Kohli 2016 runs").route == "DATA"


def test_cheaper_router_model_is_used_for_classification(backend, fake_llm_factory) -> None:
    router, main = fake_llm_factory(["CONCEPT"]), fake_llm_factory(["An answer."])
    Agent(main, backend, use_router=True, router_llm=router).ask("What is a free hit?")
    assert len(router.calls) == 1 and len(main.calls) == 1
