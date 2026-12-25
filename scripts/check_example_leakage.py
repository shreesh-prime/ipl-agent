"""Check that the RAG example bank doesn't leak eval answers.

If an example in knowledge/examples.yaml is essentially an eval question, retrieving it would hand
the model the answer and inflate the score. This prints, for each eval question, the most similar
example by word overlap (Jaccard) and flags any pair above the threshold, or any example whose SQL
is identical to an eval question's gold SQL.

Usage:
    python scripts/check_example_leakage.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ipl_agent.evaluate import load_questions  # noqa: E402
from ipl_agent.rag import load_examples  # noqa: E402

THRESHOLD = 0.6

# Pairs flagged by the threshold that were reviewed by hand and kept, with the reason.
REVIEWED = {
    ("q02", "How many runs did Shikhar Dhawan score in the 2021 season?"):
        "same sentence pattern, but a different player and season, so it doesn't reveal q02's answer",
}


def words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def norm_sql(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().upper())


examples = load_examples()
flagged = 0
import sys as _sys
_qpath = _sys.argv[_sys.argv.index("--questions") + 1] if "--questions" in _sys.argv else "eval/questions.yaml"
for q in load_questions(_qpath):
    best = max(examples, key=lambda e: len(words(q.question) & words(e.text)) / len(words(q.question) | words(e.text)))
    score = len(words(q.question) & words(best.text)) / len(words(q.question) | words(best.text))
    same_sql = any(norm_sql(e.meta["sql"]) == norm_sql(q.sql) for e in examples)
    flag = " <-- CHECK" if score >= THRESHOLD or same_sql else ""
    if flag and (q.id, best.text) in REVIEWED:
        flag = f"  (reviewed: {REVIEWED[(q.id, best.text)]})"
    flagged += "CHECK" in flag
    print(f"{q.id}  {score:.2f}  {best.text[:70]}{flag}")

print(f"\n{flagged} eval question(s) flagged (Jaccard >= {THRESHOLD} or identical SQL).")
sys.exit(1 if flagged else 0)
