"""Retrieval-augmented generation: find the context that should go into the prompt.

Two collections are searched:
  - examples:  solved question -> SQL pairs (knowledge/examples.yaml). The closest few are put
               in the SQL prompt as worked examples (dynamic few-shot), instead of one fixed example.
  - glossary:  short passages on cricket rules, metrics, IPL history and the data itself
               (knowledge/*.md), used to answer "what does X mean?" questions and to give the SQL
               step definitions when it needs them.

Two retrievers implement the same interface, so they can be compared in the eval:
  - BM25Retriever: keyword matching, no API calls, the baseline.
  - EmbeddingRetriever: semantic search with OpenAI embeddings. Document vectors are computed
    once and cached to disk; at question time only the question is embedded.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml

KNOWLEDGE_DIR = Path("knowledge")


@dataclass(frozen=True)
class Doc:
    id: str
    text: str  # what gets searched and shown to the model
    meta: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)


@dataclass(frozen=True)
class Hit:
    doc: Doc
    score: float


# ---- loading the two collections ---------------------------------------------------------


def load_examples(path: str | Path = KNOWLEDGE_DIR / "examples.yaml") -> list[Doc]:
    data = yaml.safe_load(Path(path).read_text())
    return [
        Doc(id=f"ex{i:02d}", text=e["question"].strip(), meta={"sql": e["sql"].strip()})
        for i, e in enumerate(data["examples"], 1)
    ]


def load_glossary(folder: str | Path = KNOWLEDGE_DIR) -> list[Doc]:
    """Split each Markdown file into one passage per '## ' section."""
    docs = []
    for md in sorted(Path(folder).glob("*.md")):
        text = md.read_text()
        title_match = re.search(r"^# (.+)$", text, re.MULTILINE)
        title = title_match.group(1).strip() if title_match else md.stem
        for section in re.split(r"^## ", text, flags=re.MULTILINE)[1:]:
            heading, _, body = section.partition("\n")
            docs.append(
                Doc(
                    id=f"{md.stem}:{_slug(heading)}",
                    text=f"{heading.strip()}\n{body.strip()}",
                    meta={"source": f"{title} › {heading.strip()}", "file": md.name},
                )
            )
    return docs


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


# ---- retrievers --------------------------------------------------------------------------


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 3) -> list[Hit]: ...


_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "in", "on", "for", "to", "and", "or", "is", "was", "what", "which",
         "who", "how", "did", "does", "do", "has", "have", "with", "by", "at", "his", "her", "their"}


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25Retriever:
    """Okapi BM25 over word tokens. Fast, deterministic, needs no API key."""

    name = "bm25"

    def __init__(self, docs: list[Doc], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1, self.b = k1, b
        self.doc_tokens = [_tokens(d.text) for d in docs]
        self.avg_len = sum(map(len, self.doc_tokens)) / max(len(docs), 1)
        df: Counter[str] = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(toks) for toks in self.doc_tokens]

    def search(self, query: str, k: int = 3) -> list[Hit]:
        q = _tokens(query)
        scored = []
        for doc, tf, toks in zip(self.docs, self.tf, self.doc_tokens):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(toks) / self.avg_len))
            if s > 0:
                scored.append(Hit(doc, s))
        scored.sort(key=lambda h: -h.score)
        return scored[:k]


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbedder:
    def __init__(self, model: str = "text-embedding-3-small") -> None:
        from openai import OpenAI

        self.name = model
        self.client = OpenAI()  # reads OPENAI_API_KEY

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self.client.embeddings.create(model=self.name, input=texts)
        return [d.embedding for d in resp.data]


class EmbeddingRetriever:
    """Cosine similarity over embeddings, with document vectors cached to a JSON file."""

    def __init__(self, docs: list[Doc], embedder: Embedder, cache_dir: str | Path = KNOWLEDGE_DIR / ".index") -> None:
        import numpy as np

        self.docs = docs
        self.embedder = embedder
        self.name = f"embeddings:{embedder.name}"
        digest = hashlib.sha256(
            (embedder.name + "\n".join(d.text for d in docs)).encode()
        ).hexdigest()[:16]
        cache = Path(cache_dir) / f"{digest}.json"
        if cache.exists():
            vectors = json.loads(cache.read_text())
        else:
            vectors = embedder.embed([d.text for d in docs])
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(vectors))
        m = np.asarray(vectors, dtype="float32")
        self.matrix = m / np.linalg.norm(m, axis=1, keepdims=True)

    def search(self, query: str, k: int = 3) -> list[Hit]:
        import numpy as np

        q = np.asarray(self.embedder.embed([query])[0], dtype="float32")
        q /= np.linalg.norm(q)
        scores = self.matrix @ q
        order = np.argsort(-scores)[:k]
        return [Hit(self.docs[i], float(scores[i])) for i in order]


# ---- the bundle the agent uses -----------------------------------------------------------


@dataclass
class Knowledge:
    examples: Retriever
    glossary: Retriever

    @classmethod
    def build(cls, method: str = "bm25", folder: str | Path = KNOWLEDGE_DIR) -> "Knowledge":
        ex, gl = load_examples(Path(folder) / "examples.yaml"), load_glossary(folder)
        if method == "bm25":
            return cls(BM25Retriever(ex), BM25Retriever(gl))
        if method == "embeddings":
            embedder = OpenAIEmbedder()
            return cls(EmbeddingRetriever(ex, embedder, Path(folder) / ".index"),
                       EmbeddingRetriever(gl, embedder, Path(folder) / ".index"))
        raise ValueError(f"Unknown retrieval method {method!r}; use 'bm25' or 'embeddings'")


def format_examples(hits: list[Hit]) -> str:
    parts = []
    for h in hits:
        parts.append(f"Question: {h.doc.text}\n<sql>\n{h.doc.meta['sql']}\n</sql>")
    return "\n\n".join(parts)


def format_passages(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{h.doc.meta['source']}]\n{h.doc.text}" for h in hits)
