"""Evaluation harness: run the agent on questions with hand-written answers and
measure accuracy, retries, tokens, cost, and latency.

A prediction counts as correct when its result contains the gold result: every
gold column matches some predicted column (numbers within 0.06, so 222.93 and
222.9 agree; text case-insensitive), and the gold rows equal the predicted rows
projected onto those columns, compared as sets. Extra predicted columns are
allowed. Row order only matters for questions marked `ordered: true`.

Comparing as sets means a tie doesn't count as wrong: asked for Kohli's highest
score, a query that returns both of his 113s (2016 and 2024) is right, even
though the gold query returns one row. This is execution accuracy, the standard
text-to-SQL metric, loosened so that column names, extra context columns,
rounding, and duplicate rows don't count as failures.
"""
from __future__ import annotations

import csv
import datetime as dt
import decimal
import itertools
import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from .db import Backend, QueryResult
from .graph import Agent

TOLERANCE = 0.06


def _norm(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float, decimal.Decimal)):
        return round(float(v), 2)
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()[:10]
    s = str(v).strip()
    try:
        return round(float(s), 2)
    except ValueError:
        return s.casefold()


def _eq(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= TOLERANCE
    return bool(a == b)


def _rows_equal(a: list[tuple[Any, ...]], b: list[tuple[Any, ...]]) -> bool:
    return len(a) == len(b) and all(
        len(ra) == len(rb) and all(_eq(x, y) for x, y in zip(ra, rb)) for ra, rb in zip(a, b)
    )


def _sort_key(row: tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple((0, v) if isinstance(v, float) else (1, "" if v is None else str(v)) for v in row)


def _dedupe(rows: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    out: list[tuple[Any, ...]] = []
    for r in rows:
        if not any(_rows_equal([r], [o]) for o in out):
            out.append(r)
    return out


def results_match(gold: QueryResult, pred: QueryResult, ordered: bool = False) -> bool:
    if not gold.rows or not pred.rows:
        return not gold.rows and not pred.rows
    if ordered and len(gold.rows) != len(pred.rows):
        return False
    g_cols = list(zip(*[[_norm(v) for v in r] for r in gold.rows]))
    p_cols = list(zip(*[[_norm(v) for v in r] for r in pred.rows]))

    def values(col: tuple[Any, ...]) -> list[tuple[Any, ...]]:
        return sorted(_dedupe([(v,) for v in col]), key=_sort_key)

    # Candidate predicted columns for each gold column: same set of values.
    candidates: list[list[int]] = []
    for gc in g_cols:
        gv = values(gc)
        matches = [j for j, pc in enumerate(p_cols) if _rows_equal(gv, values(pc))]
        if not matches:
            return False
        candidates.append(matches)

    g_rows = [tuple(c[i] for c in g_cols) for i in range(len(gold.rows))]
    for combo in itertools.islice(itertools.product(*candidates), 2000):
        if len(set(combo)) != len(combo):
            continue
        p_rows = [tuple(p_cols[j][i] for j in combo) for i in range(len(pred.rows))]
        if ordered:
            if _rows_equal(g_rows, p_rows):
                return True
        elif _rows_equal(sorted(_dedupe(g_rows), key=_sort_key), sorted(_dedupe(p_rows), key=_sort_key)):
            return True
    return False


@dataclass
class Question:
    id: str
    question: str
    sql: str
    ordered: bool = False
    tags: tuple[str, ...] = ()
    # Ambiguous questions: other fair readings that also count as correct.
    alt_sql: tuple[str, ...] = ()

    @property
    def ambiguous(self) -> bool:
        return "ambiguous" in self.tags


def load_questions(path: str | Path = "eval/questions.yaml") -> list[Question]:
    data = yaml.safe_load(Path(path).read_text())
    return [
        Question(
            id=str(q["id"]),
            question=q["question"].strip(),
            sql=q["sql"].strip(),
            ordered=bool(q.get("ordered", False)),
            tags=tuple(q.get("tags", [])),
            alt_sql=tuple(a.strip() for a in q.get("alt_sql", [])),
        )
        for q in data["questions"]
    ]


@dataclass
class QuestionResult:
    id: str
    question: str
    correct: bool
    first_try_correct: bool
    retries: int
    ran: bool
    predicted_sql: str
    last_problem: str | None
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cost_usd: float
    latency_s: float
    tags: tuple[str, ...]
    attempts: list[dict[str, Any]]
    ambiguous: bool = False
    assumptions: str = ""  # the reading the agent stated, if any


def evaluate(
    agent: Agent,
    backend: Backend,
    questions: list[Question],
    progress: bool = True,
) -> tuple[list[QuestionResult], dict[str, Any]]:
    results: list[QuestionResult] = []
    for i, q in enumerate(questions, 1):
        golds = [backend.run(sql) for sql in (q.sql, *q.alt_sql)]
        out = agent.ask(q.question)
        correct = out.result is not None and any(
            results_match(g, out.result, q.ordered) for g in golds
        )
        u = out.usage
        r = QuestionResult(
            id=q.id,
            question=q.question,
            correct=correct,
            first_try_correct=correct and out.retries == 0,
            retries=out.retries,
            ran=out.succeeded,
            predicted_sql=out.sql,
            last_problem=out.attempts[-1]["problem"] if out.attempts else None,
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            cache_read_tokens=u.cache_read_tokens,
            cost_usd=u.cost_usd,
            latency_s=round(out.latency_s, 2),
            tags=q.tags,
            attempts=[dict(a) for a in out.attempts],  # every query tried, and why it failed
            ambiguous=q.ambiguous,
            assumptions=out.assumptions,
        )
        results.append(r)
        if progress:
            mark = "PASS" if correct else "FAIL"
            print(f"[{i:>2}/{len(questions)}] {mark}  {q.id}  retries={r.retries}  ${r.cost_usd:.4f}")
    return results, summarize(results)


def summarize(results: list[QuestionResult]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "accuracy": round(sum(r.correct for r in results) / n, 3),
        "first_try_accuracy": round(sum(r.first_try_correct for r in results) / n, 3),
        "fixed_by_retry": sum(r.correct and r.retries > 0 for r in results),
        "ran_ok_rate": round(sum(r.ran for r in results) / n, 3),
        "avg_retries": round(statistics.mean(r.retries for r in results), 2),
        "avg_input_tokens": round(statistics.mean(r.input_tokens for r in results)),
        "avg_output_tokens": round(statistics.mean(r.output_tokens for r in results)),
        "avg_cost_usd": round(statistics.mean(r.cost_usd for r in results), 5),
        "total_cost_usd": round(sum(r.cost_usd for r in results), 4),
        "avg_latency_s": round(statistics.mean(r.latency_s for r in results), 2),
        **_assumption_stats(results),
    }


def _assumption_stats(results: list[QuestionResult]) -> dict[str, Any]:
    """How often the agent stated its reading: it should on ambiguous questions, rarely on clear ones."""
    amb = [r for r in results if r.ambiguous]
    clear = [r for r in results if not r.ambiguous]
    if not amb:
        return {}
    return {
        "ambiguous_n": len(amb),
        "assumption_rate_ambiguous": round(sum(bool(r.assumptions) for r in amb) / len(amb), 3),
        "assumption_rate_clear": round(sum(bool(r.assumptions) for r in clear) / max(len(clear), 1), 3),
    }


# summary.csv keeps one fixed set of columns so rows from different runs line up.
_CSV_FIELDS = [
    "timestamp", "model", "prompt_version", "backend", "n", "accuracy", "first_try_accuracy",
    "fixed_by_retry", "ran_ok_rate", "avg_retries", "avg_input_tokens", "avg_output_tokens",
    "avg_cost_usd", "total_cost_usd", "avg_latency_s",
]


def save_results(
    results: list[QuestionResult],
    summary: dict[str, Any],
    *,
    model: str,
    prompt_version: str,
    backend_name: str,
    out_dir: str | Path = "eval/results",
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = out / f"{stamp}_{model}_{prompt_version}_{backend_name}.json"
    meta = {"timestamp": stamp, "model": model, "prompt_version": prompt_version, "backend": backend_name}
    path.write_text(json.dumps({**meta, "summary": summary, "results": [asdict(r) for r in results]}, indent=2))

    summary_csv = out / "summary.csv"
    row = {**meta, **summary}
    new_file = not summary_csv.exists()
    with summary_csv.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    return path
