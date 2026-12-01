"""
Unit tests for the pure scoring functions in src/eval.py.

No Ollama, no ChromaDB — these only exercise the metric maths and the judge's
reply parser, so they run in a second:

    python tests/test_metrics.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from eval import (  # noqa: E402
    hit_rate,
    parse_score,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

REPORT = "annual_report.pdf"
OTHER = "some_other_paper.pdf"


def test_source_aware_matching():
    """A matching page in the WRONG document must not count as a hit."""
    gold = {(REPORT, 11)}
    assert hit_rate([(REPORT, 11)], gold) == 1.0
    assert hit_rate([(OTHER, 11)], gold) == 0.0
    assert hit_rate([(REPORT, 12)], gold) == 0.0


def test_page_only_gold_matches_any_document():
    """source=None (single-PDF corpus) falls back to page-only matching."""
    gold = {(None, 11)}
    assert hit_rate([(OTHER, 11)], gold) == 1.0
    assert hit_rate([(OTHER, 12)], gold) == 0.0


def test_reciprocal_rank_uses_first_relevant_position():
    gold = {(REPORT, 5)}
    assert reciprocal_rank([(REPORT, 5), (REPORT, 9)], gold) == 1.0
    assert reciprocal_rank([(REPORT, 9), (REPORT, 5)], gold) == 0.5
    assert reciprocal_rank([(OTHER, 5), (REPORT, 5)], gold) == 0.5  # wrong doc first
    assert reciprocal_rank([(REPORT, 9)], gold) == 0.0


def test_recall_counts_distinct_gold_refs_covered():
    gold = {(REPORT, 2), (REPORT, 3)}
    assert recall_at_k([(REPORT, 2), (REPORT, 3)], gold) == 1.0
    assert recall_at_k([(REPORT, 2)], gold) == 0.5
    # Retrieving the same gold page twice is not extra coverage.
    assert recall_at_k([(REPORT, 2), (REPORT, 2)], gold) == 0.5
    assert recall_at_k([(REPORT, 2)], set()) == 0.0


def test_precision_divides_by_k():
    gold = {(REPORT, 2)}
    assert precision_at_k([(REPORT, 2), (OTHER, 2), (REPORT, 8), (REPORT, 9)], gold, k=4) == 0.25
    assert precision_at_k([], gold, k=0) == 0.0


def test_parse_score_normalises_instead_of_clamping():
    """Verbose judge replies used to clamp to a false perfect 1.0."""
    assert parse_score("0.85") == 0.85
    assert parse_score("9/10") == 0.9
    assert parse_score("Score: 85%") == 0.85
    assert parse_score("I would rate it 8 out of 10") == 0.8
    assert parse_score("1") == 1.0
    assert parse_score("0") == 0.0


def test_parse_score_rejects_unusable_replies():
    assert parse_score("I cannot rate this") is None
    assert parse_score("7") is None       # bare out-of-range number: not a 0-1 score
    assert parse_score("1/0") is None     # degenerate fraction


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"  ok  {test.__name__}")
    print(f"\n{len(tests)} tests passed.")
