"""Render the full conceptual design flow to docs/conceptual_flow.png.

Unlike make_architecture.py (which shows only ingest + query), this draws all
four flows around the single shared ChromaDB store: ingest.py is the only
writer; query (rag.py), EDA (eda.py) and evaluation (eval.py) all read.

Run:  python docs/make_conceptual_flow.py
Pure matplotlib (no graphviz) so it runs in this project's venv.
"""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "conceptual_flow.png"

# fill / edge / faint-band colors per flow
INGEST, INGEST_E, INGEST_B = "#dbeafe", "#3b82f6", "#eff6ff"   # blue
QUERY,  QUERY_E,  QUERY_B  = "#dcfce7", "#22c55e", "#f0fdf4"   # green
EDA,    EDA_E,    EDA_B    = "#ede9fe", "#8b5cf6", "#f5f3ff"   # purple
EVAL,   EVAL_E,   EVAL_B   = "#ffe4e6", "#f43f5e", "#fff1f2"   # rose
STORE,  STORE_E            = "#fde68a", "#d97706"              # amber (shared)


def box(ax, x, y, text, fc, ec, w=3.0, h=1.0, fs=8.0):
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        linewidth=1.7, facecolor=fc, edgecolor=ec, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=4)


def band(ax, x0, y0, w, h, fc):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.02",
                                facecolor=fc, edgecolor="none", zorder=0))


def arrow(ax, p1, p2, color="#555", ls="-", lw=2.0, rad=0.0, label=None,
          dx=0.0, dy=0.16, fs=7.0):
    ax.annotate("", xy=p2, xytext=p1, zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                linestyle=ls, connectionstyle=f"arc3,rad={rad}",
                                shrinkA=2, shrinkB=2))
    if label:
        ax.text((p1[0] + p2[0]) / 2 + dx, (p1[1] + p2[1]) / 2 + dy, label,
                fontsize=fs, color=color, ha="center", va="center", style="italic")


def column(ax, x, centers, fc, ec):
    """Draw the vertical read-path arrows connecting a column of boxes."""
    for top, bot in zip(centers, centers[1:]):
        arrow(ax, (x, top - 0.5), (x, bot + 0.5), color=ec, lw=1.8)


fig = Figure(figsize=(16, 12.5))
ax = fig.subplots()
ax.set_xlim(0, 16)
ax.set_ylim(0, 12.5)
ax.axis("off")

ax.text(8, 12.05, "Local PDF-RAG — Conceptual Design Flow",
        ha="center", fontsize=16, fontweight="bold")
ax.text(8, 11.6, "ingest.py WRITES · query / EDA / evaluation all READ · one shared embedding model + one ChromaDB store",
        ha="center", fontsize=9, color="#444", style="italic")

# ------------------------------------------------------------------ #
# (1) INGESTION — offline write path
# ------------------------------------------------------------------ #
band(ax, 0.6, 9.75, 13.2, 1.35, INGEST_B)
ax.text(0.85, 10.85, "①  INGESTION — offline, once per corpus  ·  src/ingest.py",
        fontsize=10, fontweight="bold", color=INGEST_E)

yi = 10.25
ix = [2.2, 5.4, 8.6, 11.8]
box(ax, ix[0], yi, "PDF files\ndata/pdfs/", INGEST, INGEST_E, w=2.6)
box(ax, ix[1], yi, "PyPDFLoader\ntext + page metadata", INGEST, INGEST_E, w=2.6)
box(ax, ix[2], yi, "Text Splitter\n800 / 100 overlap", INGEST, INGEST_E, w=2.6)
box(ax, ix[3], yi, "OllamaEmbeddings\nnomic-embed-text · 768-dim", INGEST, INGEST_E, w=2.6)
for a, b in zip(ix, ix[1:]):
    arrow(ax, (a + 1.3, yi), (b - 1.3, yi), color=INGEST_E)

# ------------------------------------------------------------------ #
# Shared store
# ------------------------------------------------------------------ #
box(ax, 8.0, 8.5, "ChromaDB   ·   chroma_db/   (persisted, collection “pdf_chat”)\n"
    "vectors  +  chunk text  +  metadata (source, page)   —   ONE shared store",
    STORE, STORE_E, w=13.0, h=1.1, fs=10.5)

# write arrow: last ingest box -> store
arrow(ax, (ix[3], yi - 0.5), (ix[3], 9.05), color=STORE_E,
      label="index / write  (upsert by content hash → no duplicates)", dy=0.22, fs=7.5)

# read arrows: store -> three consumer columns
arrow(ax, (3.0, 7.95), (3.0, 7.2), color=STORE_E, ls=(0, (4, 3)),
      label="read", dx=0.55, dy=0.0, fs=7.5)
arrow(ax, (8.0, 7.95), (8.0, 7.2), color=STORE_E, ls=(0, (4, 3)),
      label="read: all chunks + embeddings", dx=0.0, dy=0.22, fs=7.5)
arrow(ax, (13.0, 7.95), (13.0, 7.2), color=STORE_E, ls=(0, (4, 3)),
      label="read", dx=0.6, dy=0.0, fs=7.5)

# ------------------------------------------------------------------ #
# consumer column background bands
# ------------------------------------------------------------------ #
band(ax, 1.2, 1.0, 3.6, 6.05, QUERY_B)
band(ax, 6.2, 2.3, 3.6, 4.75, EDA_B)
band(ax, 11.2, 1.0, 3.6, 6.05, EVAL_B)

# ------------------------------------------------------------------ #
# (2) QUERY — read path, every question
# ------------------------------------------------------------------ #
xq, cq = 3.0, [6.7, 5.45, 4.2, 2.95, 1.7]
box(ax, xq, cq[0], "Question\n(Streamlit / CLI)", QUERY, QUERY_E)
box(ax, xq, cq[1], "Embed query\n(SAME model)", QUERY, QUERY_E)
box(ax, xq, cq[2], "Similarity search\ntop-k = 4", QUERY, QUERY_E)
box(ax, xq, cq[3], "Prompt + LLM\nllama3.2:3b · temp 0.1\nanswer ONLY from context", QUERY, QUERY_E)
box(ax, xq, cq[4], "Answer\n+ source pages", QUERY, QUERY_E)
column(ax, xq, cq, QUERY, QUERY_E)
ax.text(xq, 0.55, "②  QUERY — every question · src/rag.py · app.py",
        ha="center", fontsize=9, fontweight="bold", color=QUERY_E)

# ------------------------------------------------------------------ #
# (3) EDA — read path, corpus analysis
# ------------------------------------------------------------------ #
xe, ce = 8.0, [6.7, 5.45, 4.2, 2.95]
box(ax, xe, ce[0], "load_indexed_chunks\n(pull vectors back — no re-embed)", EDA, EDA_E)
box(ax, xe, ce[1], "Corpus summary\nper-doc chunk / page / word counts", EDA, EDA_E)
box(ax, xe, ce[2], "Chunk-length hist · top words\nUMAP / PCA 2D scatter", EDA, EDA_E)
box(ax, xe, ce[3], "Charts → eda_output/\n+ app EDA tab", EDA, EDA_E)
column(ax, xe, ce, EDA, EDA_E)
ax.text(xe, 1.85, "③  EDA — corpus structure · src/eda.py",
        ha="center", fontsize=9, fontweight="bold", color=EDA_E)

# ------------------------------------------------------------------ #
# (4) EVALUATION — read path, golden set
# ------------------------------------------------------------------ #
xv, cv = 13.0, [6.7, 5.45, 4.2, 2.95]
box(ax, xv, cv[0], "golden_questions.json\n(question · answer · 0-based pages)", EVAL, EVAL_E)
box(ax, xv, cv[1], "Retrieval metrics (pure Python)\nHitRate@k · MRR · Recall · Precision\nk = 3 / 4 / 5 ablation", EVAL, EVAL_E)
box(ax, xv, cv[2], "Answer quality — LLM-as-judge\nfaithfulness + relevancy\n(3B judge · noisy → directional)", EVAL, EVAL_E)
box(ax, xv, cv[3], "Report / Evaluation tab\n(worst questions flagged)", EVAL, EVAL_E)
column(ax, xv, cv, EVAL, EVAL_E)
# eval reuses the query pipeline (retriever + LLM) rather than reimplementing it
ax.text(xv, 2.15, "↩ also reuses ② query pipeline\n(rag.answer_question — retriever + LLM)",
        ha="center", fontsize=7.5, color="#64748b", style="italic")
ax.text(xv, 0.55, "④  EVALUATION — quality gates · src/eval.py",
        ha="center", fontsize=9, fontweight="bold", color=EVAL_E)

# footer: entry points
ax.text(8, 0.12,
        "Entry points:  CLI  (ingest.py · rag.py · eda.py · eval.py)      "
        "|      Streamlit  app.py  (Chat + Evaluation + EDA tabs · live upload → ingest)      "
        "|      shared config lives in ingest.py",
        ha="center", fontsize=8, color="#555")

fig.tight_layout()
fig.savefig(OUT, dpi=130, bbox_inches="tight")
print(f"wrote {OUT}")
