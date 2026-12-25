"""The result comparison that decides whether the agent's answer is correct."""
from ipl_agent.db import QueryResult
from ipl_agent.evaluate import results_match, summarize, QuestionResult


def qr(cols, rows):
    return QueryResult(cols, rows)


def test_same_values_different_column_names() -> None:
    assert results_match(qr(["RUNS"], [(973,)]), qr(["TOTAL_RUNS"], [(973,)]))


def test_rounding_differences_are_tolerated() -> None:
    gold = qr(["BATTER", "SR"], [("AB de Villiers", 222.91)])
    assert results_match(gold, qr(["BATTER", "STRIKE_RATE"], [("AB de Villiers", 222.9133)]))
    assert results_match(gold, qr(["BATTER", "STRIKE_RATE"], [("AB de Villiers", 222.9)]))
    assert not results_match(gold, qr(["BATTER", "STRIKE_RATE"], [("AB de Villiers", 221.5)]))


def test_extra_predicted_columns_are_allowed() -> None:
    gold = qr(["BOWLER", "ECON"], [("SP Narine", 7.25)])
    pred = qr(["BOWLER", "BALLS", "ECON"], [("SP Narine", 1234, 7.25)])
    assert results_match(gold, pred)


def test_missing_gold_column_fails() -> None:
    gold = qr(["BOWLER", "ECON"], [("SP Narine", 7.25)])
    assert not results_match(gold, qr(["BOWLER"], [("SP Narine",)]))


def test_case_insensitive_text_and_column_order() -> None:
    gold = qr(["BATTER", "RUNS"], [("V Kohli", 973)])
    assert results_match(gold, qr(["RUNS", "NAME"], [(973.0, "v kohli")]))


def test_row_order_ignored_unless_ordered() -> None:
    gold = qr(["PHASE", "SR"], [("Death", 188.38), ("Middle", 125.8)])
    pred = qr(["PHASE", "SR"], [("Middle", 125.8), ("Death", 188.38)])
    assert results_match(gold, pred)
    assert not results_match(gold, pred, ordered=True)


def test_rows_must_line_up_not_just_columns() -> None:
    # Each column matches as a multiset, but the pairs are swapped: this is wrong.
    gold = qr(["P", "SR"], [("Death", 188.38), ("Middle", 125.8)])
    pred = qr(["P", "SR"], [("Death", 125.8), ("Middle", 188.38)])
    assert not results_match(gold, pred)


def test_extra_or_missing_rows_fail_and_empty_matches_empty() -> None:
    assert not results_match(qr(["X"], [(1,)]), qr(["X"], [(1,), (2,)]))
    assert not results_match(qr(["X"], [(1,), (2,)]), qr(["X"], [(1,)]))
    assert results_match(qr(["TEAM"], []), qr(["TEAM"], []))
    assert not results_match(qr(["TEAM"], []), qr(["TEAM"], [("Mumbai Indians",)]))


def test_tied_rows_are_not_penalized() -> None:
    # Kohli has two innings of 113. Returning both still answers "what is his highest score?"
    gold = qr(["HIGHEST"], [(113,)])
    pred = qr(["BATTER", "RUNS", "MATCH_DATE"], [("V Kohli", 113, "2016-05-18"), ("V Kohli", 113, "2024-04-06")])
    assert results_match(gold, pred)


def test_summary_counts_retry_fixes() -> None:
    def r(correct: bool, retries: int) -> QuestionResult:
        return QuestionResult("q", "?", correct, correct and retries == 0, retries, True, "", None,
                              1000, 100, 0, 0.004, 1.0, (), [])

    s = summarize([r(True, 0), r(True, 1), r(False, 2), r(True, 0)])
    assert s["accuracy"] == 0.75
    assert s["first_try_accuracy"] == 0.5
    assert s["fixed_by_retry"] == 1
    assert s["total_cost_usd"] == 0.016
