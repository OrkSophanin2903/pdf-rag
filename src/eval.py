"""
Stage 6 — Evaluation.

Two parts, both fully local (no paid API, no RAGAS dependency):

  1. Retrieval metrics (Hit Rate@k, MRR, Recall@k, Precision@k) — pure Python,
     no LLM. Measures whether the right chunks come back.
  2. Answer-quality metrics (faithfulness, answer relevancy) — a lightweight
     local LLM-as-judge using the same Ollama model.

NOTE on the judge: a small 3B model is a NOISY judge. Treat its scores as
directional signals and always inspect the low-scoring questions by hand.
(This is the same caveat RAGAS carries; we use a local judge here because the
installed RAGAS is incompatible with the project's LangChain 1.x stack.)

Golden set — data/golden_questions.json, a list of objects:
  {
    "question": "What was total revenue in 2024?",
    "answer":   "Total revenue was $1.2 billion.",   # ground-truth answer
    "source":   "annual_report.pdf",   # PDF the answer lives in (see below)
    "pages":    [11]    # page(s) the answer lives on, using PyPDFLoader's
                        # 0-BASED page metadata (page 0 == first page)
  }
See data/golden_questions.example.json for a template.

NOTE on "source": page numbers alone are ambiguous once the corpus holds more
than one PDF — every document has a page 0, so a chunk from the wrong paper's
page 0 would score as a hit. Give each entry the filename its answer lives in
and retrieval is scored on (source, page). "source" is optional for a
single-PDF corpus; without it an entry falls back to page-only matching.
"""

import json
import re
from pathlib import Path

from rag import answer_question, format_docs, get_llm, get_retriever

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = PROJECT_ROOT / "data" / "golden_questions.json"


# --------------------------------------------------------------------------- #
# Golden set
# --------------------------------------------------------------------------- #
def load_golden(path=GOLDEN_PATH):
    if not path.exists():
        raise SystemExit(
            f"No golden set at {path}.\n"
            f"Copy data/golden_questions.example.json → {path.name} and fill it "
            f"in for your PDF (question, answer, source filename, and 0-based pages)."
        )
    items = json.loads(path.read_text())
    if not items:
        raise SystemExit(f"Golden set at {path} is empty — add at least one question.")
    for it in items:
        # A gold reference is (source filename, page); source None == any document.
        source = it.get("source")
        it["refs"] = {(source, p) for p in it.get("pages", [])}
    return items


def doc_refs(docs):
    """The (source filename, page) of each retrieved chunk — what gets scored."""
    return [(Path(d.metadata.get("source", "")).name, d.metadata.get("page")) for d in docs]


# --------------------------------------------------------------------------- #
# Retrieval metrics — pure functions over (source, page) refs (easy to unit-test)
# --------------------------------------------------------------------------- #
def is_relevant(ref, relevant_refs):
    """True if a retrieved ref matches any gold ref (gold source None = any doc)."""
    source, page = ref
    return any(
        page == gold_page and (gold_source is None or gold_source == source)
        for gold_source, gold_page in relevant_refs
    )


def hit_rate(retrieved_refs, relevant_refs):
    return 1.0 if any(is_relevant(r, relevant_refs) for r in retrieved_refs) else 0.0


def reciprocal_rank(retrieved_refs, relevant_refs):
    for rank, ref in enumerate(retrieved_refs, start=1):
        if is_relevant(ref, relevant_refs):
            return 1.0 / rank
    return 0.0


def recall_at_k(retrieved_refs, relevant_refs):
    """Fraction of the gold refs that were retrieved."""
    if not relevant_refs:
        return 0.0
    covered = sum(
        1 for gold in relevant_refs if any(is_relevant(r, {gold}) for r in retrieved_refs)
    )
    return covered / len(relevant_refs)


def precision_at_k(retrieved_refs, relevant_refs, k):
    if k == 0:
        return 0.0
    return sum(1 for r in retrieved_refs if is_relevant(r, relevant_refs)) / k


def evaluate_retrieval(golden, k=4):
    """Average retrieval metrics over the golden set for a given k."""
    if not golden:
        return {"hit_rate": 0.0, "mrr": 0.0, "recall": 0.0, "precision": 0.0}
    retriever = get_retriever(k=k)
    totals = {"hit_rate": 0.0, "mrr": 0.0, "recall": 0.0, "precision": 0.0}
    for item in golden:
        refs = doc_refs(retriever.invoke(item["question"]))
        rel = item["refs"]
        totals["hit_rate"] += hit_rate(refs, rel)
        totals["mrr"] += reciprocal_rank(refs, rel)
        totals["recall"] += recall_at_k(refs, rel)
        totals["precision"] += precision_at_k(refs, rel, k)
    n = len(golden)
    return {metric: value / n for metric, value in totals.items()}


# --------------------------------------------------------------------------- #
# Answer-quality metrics — local LLM-as-judge
# --------------------------------------------------------------------------- #
_NUMBER = r"[-+]?\d*\.?\d+"
_PERCENT_RE = re.compile(rf"({_NUMBER})\s*%")
_FRACTION_RE = re.compile(rf"({_NUMBER})\s*(?:/|\s+out of\s+)\s*({_NUMBER})")
_SCORE_RE = re.compile(_NUMBER)


def parse_score(raw):
    """Parse a judge reply into a 0.0–1.0 score, or None if it isn't a score.

    A small model often ignores "reply with only a number" and answers "9/10" or
    "85%". Those must be normalised, not clamped — clamping turned every such
    reply into a perfect 1.0 and silently inflated the averages. Anything still
    outside 0–1 after normalising is treated as unscored rather than guessed at.
    """
    if fraction := _FRACTION_RE.search(raw):
        numerator, denominator = float(fraction.group(1)), float(fraction.group(2))
        return numerator / denominator if denominator else None
    if percent := _PERCENT_RE.search(raw):
        return float(percent.group(1)) / 100
    if match := _SCORE_RE.search(raw):
        value = float(match.group())
        return value if 0.0 <= value <= 1.0 else None
    return None


def _judge_score(llm, instruction, **fields):
    """Ask the judge for a single 0.0–1.0 score. Returns None if it didn't give one."""
    body = "\n\n".join(f"{name.upper()}:\n{text}" for name, text in fields.items())
    prompt = (
        f"{instruction}\n\n{body}\n\n"
        "Reply with ONLY a number between 0.0 and 1.0 (no words)."
    )
    return parse_score(llm.invoke(prompt).content)


def _mean(values):
    """Mean of the scores the judge actually returned (None = unscored, skipped)."""
    scored = [v for v in values if v is not None]
    return sum(scored) / len(scored) if scored else 0.0


def evaluate_answers(golden):
    """Generate an answer per question, then judge faithfulness + relevancy."""
    retriever = get_retriever()
    answerer = get_llm()  # built once and reused across the whole golden set
    judge = get_llm(temperature=0.0)
    rows = []
    for item in golden:
        q = item["question"]
        answer, docs = answer_question(q, retriever=retriever, llm=answerer)
        faith = _judge_score(
            judge,
            "Rate how well the ANSWER is supported by (grounded in) the CONTEXT. "
            "1.0 = every claim is supported; 0.0 = unsupported or contradicted.",
            context=format_docs(docs),
            answer=answer,
        )
        rel = _judge_score(
            judge,
            "Rate how directly the ANSWER addresses the QUESTION. "
            "1.0 = fully addresses it; 0.0 = irrelevant.",
            question=q,
            answer=answer,
        )
        rows.append({"question": q, "answer": answer, "faithfulness": faith, "relevancy": rel})
    averages = {
        "faithfulness": _mean([r["faithfulness"] for r in rows]),
        "relevancy": _mean([r["relevancy"] for r in rows]),
        "unscored": sum(
            1 for r in rows if r["faithfulness"] is None or r["relevancy"] is None
        ),
    }
    return averages, rows


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def print_retrieval_report(golden, ks=(3, 4, 5)):
    print("\n=== Retrieval metrics (k ablation) ===")
    print(f"{'k':>3} | {'HitRate':>8} | {'MRR':>6} | {'Recall':>7} | {'Precision':>9}")
    print("-" * 48)
    for k in ks:
        m = evaluate_retrieval(golden, k=k)
        print(
            f"{k:>3} | {m['hit_rate']:>8.3f} | {m['mrr']:>6.3f} | "
            f"{m['recall']:>7.3f} | {m['precision']:>9.3f}"
        )


def _fmt(score):
    return "  n/a" if score is None else f"{score:.2f}"


def print_answer_quality_report(golden):
    print("\n=== Answer-quality metrics (local LLM judge — directional only) ===")
    averages, rows = evaluate_answers(golden)
    print(f"Faithfulness: {averages['faithfulness']:.3f}   "
          f"Answer relevancy: {averages['relevancy']:.3f}")
    if averages["unscored"]:
        print(f"({averages['unscored']} question(s) the judge did not score — "
              f"excluded from the averages)")
    # Unscored questions sort first: they need inspecting just as much as low scores.
    worst = sorted(rows, key=lambda r: (r["faithfulness"] is not None and r["relevancy"] is not None,
                                        (r["faithfulness"] or 0) + (r["relevancy"] or 0)))[:3]
    print("\nLowest-scoring questions to inspect by hand:")
    for r in worst:
        print(f"  [faith={_fmt(r['faithfulness'])} rel={_fmt(r['relevancy'])}] {r['question']}")


if __name__ == "__main__":
    import sys

    golden = load_golden()
    print(f"Loaded {len(golden)} golden questions.")
    print_retrieval_report(golden)
    if "--retrieval-only" not in sys.argv:
        print_answer_quality_report(golden)
