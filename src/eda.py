"""
Lifecycle step 4 — Exploratory Data Analysis for the document corpus.

EDA for unstructured documents is different from tabular EDA: instead of
row/column statistics we look at corpus structure, chunk sizes, word frequency,
and the geometry of the embedding space.

Compute helpers return plain data (DataFrames / arrays) so they're easy to cache;
the fig_* builders turn that data into matplotlib figures for the report or the
Streamlit EDA tab. Embeddings are pulled straight from ChromaDB — no re-embedding.

Run as a script to save charts into eda_output/ and print the corpus summary:

    python src/eda.py
"""

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from ingest import get_vector_store

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "eda_output"
SAVE_DPI = 200  # print-quality for report figures without multi-MB PNGs

# Small, dependency-free stopword list for word-frequency analysis.
STOPWORDS = {
    "the", "and", "for", "are", "was", "were", "this", "that", "with", "from",
    "have", "has", "had", "not", "but", "all", "any", "can", "will", "would",
    "their", "they", "them", "its", "his", "her", "our", "your", "you", "she",
    "him", "who", "which", "what", "when", "where", "how", "than", "then",
    "into", "over", "such", "also", "may", "per", "each", "other", "more",
    "been", "being", "these", "those", "there", "about", "between", "within",
    # citation / reference-section noise from PDF extraction
    "https", "http", "www", "url", "arxiv", "org", "com", "using",
    "association", "computational", "linguistics", "proceedings",
}


# --------------------------------------------------------------------------- #
# Pull the indexed corpus back out of Chroma
# --------------------------------------------------------------------------- #
def load_indexed_chunks(vector_store=None):
    """Return {documents, embeddings, metadatas} for every chunk in the store."""
    store = vector_store or get_vector_store()
    return store._collection.get(include=["documents", "embeddings", "metadatas"])


# --------------------------------------------------------------------------- #
# Corpus statistics
# --------------------------------------------------------------------------- #
def chunk_table(data):
    """One row per chunk: source file, page, char count, word count."""
    rows = []
    for doc, meta in zip(data["documents"], data["metadatas"]):
        rows.append({
            "source": Path(meta.get("source", "?")).name,
            "page": meta.get("page"),
            "chars": len(doc),
            "words": len(doc.split()),
        })
    return pd.DataFrame(rows)


def corpus_summary(df):
    """Per-document aggregates: chunk/page counts and total words/chars."""
    g = df.groupby("source")
    summary = pd.DataFrame({
        "chunks": g.size(),
        "pages": g["page"].nunique(),
        "words": g["words"].sum(),
        "chars": g["chars"].sum(),
    }).reset_index()
    return summary


def top_words(documents, n=20):
    """Most frequent content words (>=3 letters, stopwords removed)."""
    counter = Counter()
    for doc in documents:
        for tok in re.findall(r"[a-zA-Z]{3,}", doc.lower()):
            if tok not in STOPWORDS:
                counter[tok] += 1
    return counter.most_common(n)


def project_embeddings(data, seed=42):
    """Reduce chunk embeddings to 2D (UMAP, PCA fallback for tiny corpora)."""
    emb = np.asarray(data["embeddings"], dtype=float)
    sources = [Path(m.get("source", "?")).name for m in data["metadatas"]]
    n = len(emb)
    if n < 3:
        # Not enough points for a meaningful projection.
        return np.zeros((n, 2)), sources
    try:
        import umap
        reducer = umap.UMAP(
            n_neighbors=min(15, n - 1), min_dist=0.1,
            n_components=2, random_state=seed,
        )
        xy = reducer.fit_transform(emb)
    except Exception:
        from sklearn.decomposition import PCA
        xy = PCA(n_components=2, random_state=seed).fit_transform(emb)
    return np.asarray(xy), sources


# --------------------------------------------------------------------------- #
# Figure builders (matplotlib)
# --------------------------------------------------------------------------- #
def fig_chunk_lengths(df):
    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    ax.hist(df["chars"], bins=min(30, max(5, len(df) // 2)),
            color="#4C72B0", edgecolor="white")
    median = df["chars"].median()
    ax.axvline(median, color="#C44E52", linestyle="--", linewidth=1.5,
               label=f"median {int(median)} chars")
    ax.legend()
    ax.set_title("Chunk-length distribution")
    ax.set_xlabel("Characters per chunk")
    ax.set_ylabel("Number of chunks")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))  # counts are whole numbers
    fig.tight_layout()
    return fig


def fig_top_words(words):
    labels = [w for w, _ in words][::-1]
    counts = [c for _, c in words][::-1]
    fig = Figure(figsize=(7, max(4, len(labels) * 0.3)))
    ax = fig.subplots()
    ax.barh(labels, counts, color="#55A868")
    ax.set_title("Most frequent content words")
    ax.set_xlabel("Frequency")
    fig.tight_layout()
    return fig


def fig_embedding_scatter(xy, sources):
    fig = Figure(figsize=(7, 6))
    ax = fig.subplots()
    sources = np.asarray(sources)
    for src in sorted(set(sources.tolist())):
        mask = sources == src
        ax.scatter(xy[mask, 0], xy[mask, 1], label=src, s=30, alpha=0.7)
    ax.set_title("Chunk embeddings in 2D (colored by document)")
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return fig


def main():
    data = load_indexed_chunks()
    if not data["documents"]:
        raise SystemExit("Vector store is empty — run `python src/ingest.py` first.")

    df = chunk_table(data)
    summary = corpus_summary(df)
    print("\n=== Corpus summary ===")
    print(summary.to_string(index=False))
    print(f"\nDocuments: {len(summary)} | "
          f"chunks: {len(df)} | "
          f"median {int(df['chars'].median())} chars/chunk")
    print(f"Mean words per document : {summary['words'].mean():.1f}")
    print(f"Mean chunks per document: {summary['chunks'].mean():.1f}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    fig_chunk_lengths(df).savefig(OUTPUT_DIR / "chunk_lengths.png", dpi=SAVE_DPI)
    fig_top_words(top_words(data["documents"])).savefig(OUTPUT_DIR / "top_words.png", dpi=SAVE_DPI)
    xy, sources = project_embeddings(data)
    fig_embedding_scatter(xy, sources).savefig(OUTPUT_DIR / "embeddings_2d.png", dpi=SAVE_DPI)
    print(f"\nSaved 3 charts to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
