"""Command line interface.

  ipl-agent ask "Who had the best death-over economy in 2019?"
  ipl-agent eval --prompt v1          # then --prompt v2, and compare
  ipl-agent check-gold                # run every gold query, no LLM
  ipl-agent scout --team "Chennai Super Kings" --season 2024
  ipl-agent mcp                       # start the MCP server on stdio
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import sys

from .config import Settings, load_dotenv
from .db import make_backend
from .prompts import DEFAULT_PROMPT_VERSION, SQL_PROMPTS
from .schema import SCHEMA


def _settings(args: argparse.Namespace) -> Settings:
    overrides = {}
    if getattr(args, "backend", None):
        overrides["backend"] = args.backend
    if getattr(args, "model", None):
        overrides["model"] = args.model
    return dataclasses.replace(Settings(), **overrides)


def cmd_ask(args: argparse.Namespace) -> int:
    from .factory import build_agent

    s = _settings(args)
    agent = build_agent(s, args.prompt, retrieval=args.retrieval, use_router=True)
    out = agent.ask(args.question)
    if out.route != "DATA":
        print(out.answer)
        if out.sources:
            print("\nSources: " + "; ".join(out.sources))
        print(f"\n[{out.route} · ${out.usage.cost_usd:.4f} · {out.latency_s:.1f}s]")
        return 0
    if args.show_sql and out.retrieved_examples:
        print("--- retrieved examples ---")
        for q in out.retrieved_examples:
            print(f"  {q}")
    if args.show_sql or not out.succeeded:
        for i, att in enumerate(out.attempts, 1):
            print(f"--- attempt {i} ---\n{att['sql']}")
            if att["problem"]:
                print(f"problem: {att['problem']}")
        print()
    if out.result is not None and args.show_sql:
        print(out.result.as_text(max_rows=20), "\n")
    if out.assumptions:
        print(f"(Read as: {out.assumptions})\n")
    print(out.answer)
    print(f"\n[{s.model} · {out.retries} retries · {out.usage.input_tokens} in / "
          f"{out.usage.output_tokens} out tokens · ${out.usage.cost_usd:.4f} · {out.latency_s:.1f}s]")
    return 0 if out.succeeded else 1


def cmd_eval(args: argparse.Namespace) -> int:
    from .evaluate import evaluate, load_questions, save_results
    from .factory import build_agent
    from .prompts import RETRIEVAL_PROMPTS

    s = _settings(args)
    backend = make_backend(s)
    questions = load_questions(args.questions)
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q.id in wanted]
    if args.limit:
        questions = questions[: args.limit]
    # explain=False: the eval scores the SQL, so skip the prose step and its cost.
    agent = build_agent(s, args.prompt, backend=backend, retrieval=args.retrieval,
                        k_examples=args.k_examples, explain=False)
    label = args.prompt
    if args.prompt in RETRIEVAL_PROMPTS:
        label += f"-{args.retrieval or s.retrieval}-k{args.k_examples}"
    set_name = Path(args.questions).stem
    if set_name != "questions":
        label += f"-{set_name}"
    results, summary = evaluate(agent, backend, questions)
    path = save_results(results, summary, model=s.model, prompt_version=label, backend_name=backend.name)
    print("\n" + json.dumps(summary, indent=2))
    print(f"\nSaved to {path}")
    failed = [r for r in results if not r.correct]
    if failed:
        print("\nFailed:")
        for r in failed:
            print(f"  {r.id}: {r.question}")
    return 0


def cmd_check_gold(args: argparse.Namespace) -> int:
    from .evaluate import load_questions

    backend = make_backend(_settings(args))
    bad = 0
    for q in load_questions(args.questions):
        for i, sql in enumerate((q.sql, *q.alt_sql)):
            label = q.id if i == 0 else f"{q.id} (alt {i})"
            try:
                r = backend.run(sql)
                print(f"{label}  {r.as_text(max_rows=5).replace(chr(10), '  /  ')}")
            except Exception as exc:  # report every broken gold query, not just the first
                bad += 1
                print(f"{label}  ERROR {type(exc).__name__}: {exc}")
    return 1 if bad else 0


def cmd_scout(args: argparse.Namespace) -> int:
    from .batch import write_reports
    from .llm import Usage, make_llm

    s = _settings(args)
    results = write_reports(make_llm(s.model), make_backend(s), args.team, args.season, args.out, args.workers)
    total = Usage()
    for r in results:
        total.add(r.usage)
        print(f"{'wrote ' + str(r.path) if r.path else 'skipped ' + r.player + ': ' + str(r.skipped_reason)}")
    print(f"\n{sum(1 for r in results if r.path)} reports · ${total.cost_usd:.4f}")
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from .mcp_server import build_server

    build_server(settings=_settings(args)).run("stdio")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ipl-agent", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp: argparse.ArgumentParser, model: bool = True) -> None:
        sp.add_argument("--backend", choices=["snowflake", "duckdb"], help="override IPL_BACKEND")
        if model:
            sp.add_argument("--model", help="override IPL_AGENT_MODEL")

    a = sub.add_parser("ask", help="answer one question")
    a.add_argument("question")
    a.add_argument("--prompt", default=DEFAULT_PROMPT_VERSION, choices=sorted(SQL_PROMPTS))
    a.add_argument("--show-sql", action="store_true")
    a.add_argument("--retrieval", choices=["bm25", "embeddings"], help="override IPL_RETRIEVAL")
    common(a)
    a.set_defaults(func=cmd_ask)

    e = sub.add_parser("eval", help="run the evaluation set")
    e.add_argument("--prompt", default=DEFAULT_PROMPT_VERSION, choices=sorted(SQL_PROMPTS))
    e.add_argument("--questions", default="eval/questions.yaml")
    e.add_argument("--ids", help="comma-separated question ids, e.g. q01,q07")
    e.add_argument("--limit", type=int)
    e.add_argument("--retrieval", choices=["bm25", "embeddings"], help="for prompt v5+: how examples are found")
    e.add_argument("--k-examples", type=int, default=3, help="for prompt v5+: how many examples to retrieve")
    common(e)
    e.set_defaults(func=cmd_eval)

    g = sub.add_parser("check-gold", help="run every gold query (no LLM)")
    g.add_argument("--questions", default="eval/questions.yaml")
    common(g, model=False)
    g.set_defaults(func=cmd_check_gold)

    sc = sub.add_parser("scout", help="write scouting reports for a team's squad")
    sc.add_argument("--team", required=True, help="exact name, e.g. 'Chennai Super Kings'")
    sc.add_argument("--season", type=int, required=True)
    sc.add_argument("--out", default="reports")
    sc.add_argument("--workers", type=int, default=4)
    common(sc)
    sc.set_defaults(func=cmd_scout)

    m = sub.add_parser("mcp", help="run the MCP server on stdio")
    common(m)
    m.set_defaults(func=cmd_mcp)

    sch = sub.add_parser("schema", help="print the schema the agent sees")
    sch.set_defaults(func=lambda _a: print(SCHEMA) or 0)
    return p


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
