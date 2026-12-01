"""Slide-ready version of the conceptual design flow (16:9).

Same four-flow story as make_conceptual_flow.py, but reflowed to a 16:9 canvas
with shorter labels and larger text so it drops straight onto a widescreen
slide. Exports both a high-DPI PNG (paste as image) and an SVG (stays crisp at
any size; can be ungrouped/edited in PowerPoint / Keynote / Google Slides).

Run:  python docs/make_slide_flow.py
"""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
OUT_PNG = HERE / "conceptual_flow_slide.png"
OUT_SVG = HERE / "conceptual_flow_slide.svg"

INGEST, INGEST_E, INGEST_B = "#dbeafe", "#3b82f6", "#eff6ff"   # blue
QUERY,  QUERY_E,  QUERY_B  = "#dcfce7", "#22c55e", "#f0fdf4"   # green
EDA,    EDA_E,    EDA_B    = "#ede9fe", "#8b5cf6", "#f5f3ff"   # purple
EVAL,   EVAL_E,   EVAL_B   = "#ffe4e6", "#f43f5e", "#fff1f2"   # rose
STORE,  STORE_E            = "#fde68a", "#d97706"              # amber (shared)


def box(ax, x, y, text, fc, ec, w=3.4, h=0.62, fs=8.5):
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.6, facecolor=fc, edgecolor=ec, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=4)


def band(ax, x0, y0, w, h, fc):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.02",
                                facecolor=fc, edgecolor="none", zorder=0))


def arrow(ax, p1, p2, color="#555", ls="-", lw=2.0, label=None, dx=0.0, dy=0.14, fs=7.5):
    ax.annotate("", xy=p2, xytext=p1, zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls,
                                shrinkA=2, shrinkB=2))
    if label:
        ax.text((p1[0] + p2[0]) / 2 + dx, (p1[1] + p2[1]) / 2 + dy, label,
                fontsize=fs, color=color, ha="center", va="center", style="italic")


def vcolumn(ax, x, centers, ec):
    for top, bot in zip(centers, centers[1:]):
        arrow(ax, (x, top - 0.31), (x, bot + 0.31), color=ec, lw=1.7)


fig = Figure(figsize=(16, 9))
ax = fig.subplots()
ax.set_xlim(0, 16)
ax.set_ylim(0, 9)
ax.axis("off")

ax.text(8, 8.62, "Local PDF-RAG — Conceptual Design Flow",
        ha="center", fontsize=17, fontweight="bold")
ax.text(8, 8.22, "ingest.py WRITES · query / EDA / evaluation all READ · one shared embedding model + one ChromaDB store",
        ha="center", fontsize=9, color="#444", style="italic")

# --- (1) Ingestion -------------------------------------------------- #
band(ax, 0.6, 6.95, 13.2, 1.15, INGEST_B)
ax.text(0.85, 7.95, "①  INGESTION — offline, once per corpus  ·  src/ingest.py",
        fontsize=10, fontweight="bold", color=INGEST_E)
yi, ix = 7.42, [2.2, 5.4, 8.6, 11.8]
box(ax, ix[0], yi, "PDF files\ndata/pdfs/", INGEST, INGEST_E, w=2.7, h=0.7)
box(ax, ix[1], yi, "PyPDFLoader\ntext + page", INGEST, INGEST_E, w=2.7, h=0.7)
box(ax, ix[2], yi, "Text Splitter\n800 / 100 overlap", INGEST, INGEST_E, w=2.7, h=0.7)
box(ax, ix[3], yi, "Embeddings\nnomic-embed · 768-d", INGEST, INGEST_E, w=2.7, h=0.7)
for a, b in zip(ix, ix[1:]):
    arrow(ax, (a + 1.35, yi), (b - 1.35, yi), color=INGEST_E)

# --- Shared store --------------------------------------------------- #
box(ax, 8.0, 6.05,
    "ChromaDB   ·   chroma_db/   (persisted, collection “pdf_chat”)\n"
    "vectors  +  chunk text  +  metadata (source, page)   —   ONE shared store",
    STORE, STORE_E, w=13.0, h=0.9, fs=10.5)
arrow(ax, (ix[3], yi - 0.35), (ix[3], 6.5), color=STORE_E,
      label="index / write  (upsert by hash)", dy=0.18, fs=7.5)

arrow(ax, (3.0, 5.6), (3.0, 5.16), color=STORE_E, ls=(0, (4, 3)), label="read", dx=0.5, dy=0.0)
arrow(ax, (8.0, 5.6), (8.0, 5.16), color=STORE_E, ls=(0, (4, 3)),
      label="read: all chunks + embeddings", dy=0.15)
arrow(ax, (13.0, 5.6), (13.0, 5.16), color=STORE_E, ls=(0, (4, 3)), label="read", dx=0.5, dy=0.0)

# --- consumer column bands ----------------------------------------- #
band(ax, 1.2, 0.9, 3.6, 4.4, QUERY_B)
band(ax, 6.2, 1.8, 3.6, 3.5, EDA_B)
band(ax, 11.2, 1.15, 3.6, 4.15, EVAL_B)

# --- (2) Query ------------------------------------------------------ #
xq, cq = 3.0, [4.85, 3.95, 3.05, 2.15, 1.25]
box(ax, xq, cq[0], "Question\n(Streamlit / CLI)", QUERY, QUERY_E)
box(ax, xq, cq[1], "Embed query\n(SAME model)", QUERY, QUERY_E)
box(ax, xq, cq[2], "Similarity search\ntop-k = 4", QUERY, QUERY_E)
box(ax, xq, cq[3], "Prompt + LLM · grounded\nllama3.2:3b · temp 0.1", QUERY, QUERY_E)
box(ax, xq, cq[4], "Answer\n+ source pages", QUERY, QUERY_E)
vcolumn(ax, xq, cq, QUERY_E)
ax.text(xq, 0.55, "②  QUERY — every question · rag.py · app.py",
        ha="center", fontsize=9, fontweight="bold", color=QUERY_E)

# --- (3) EDA -------------------------------------------------------- #
xe, ce = 8.0, [4.85, 3.95, 3.05, 2.15]
box(ax, xe, ce[0], "Load chunks from store\n(no re-embed)", EDA, EDA_E)
box(ax, xe, ce[1], "Corpus summary\nchunk / page / word", EDA, EDA_E)
box(ax, xe, ce[2], "Chunk hist · top words\nUMAP / PCA 2D", EDA, EDA_E)
box(ax, xe, ce[3], "Charts → eda_output/\n+ app EDA tab", EDA, EDA_E)
vcolumn(ax, xe, ce, EDA_E)
ax.text(xe, 1.45, "③  EDA — corpus structure · eda.py",
        ha="center", fontsize=9, fontweight="bold", color=EDA_E)

# --- (4) Evaluation ------------------------------------------------- #
xv, cv = 13.0, [4.85, 3.95, 3.05, 2.15]
box(ax, xv, cv[0], "golden_questions.json\nQ · answer · 0-based pages", EVAL, EVAL_E)
box(ax, xv, cv[1], "Retrieval metrics\nHitRate · MRR · Recall · Prec", EVAL, EVAL_E)
box(ax, xv, cv[2], "Answer quality\nLLM-as-judge (directional)", EVAL, EVAL_E)
box(ax, xv, cv[3], "Report / Evaluation tab\nworst questions flagged", EVAL, EVAL_E)
vcolumn(ax, xv, cv, EVAL_E)
ax.text(xv, 1.5, "↩ also reuses ② query pipeline",
        ha="center", fontsize=7.5, color="#64748b", style="italic")
ax.text(xv, 0.55, "④  EVALUATION — quality gates · eval.py",
        ha="center", fontsize=9, fontweight="bold", color=EVAL_E)

ax.text(8, 0.18,
        "Entry points:  CLI (ingest · rag · eda · eval.py)     |     "
        "Streamlit app.py (Chat + Evaluation + EDA)     |     shared config in ingest.py",
        ha="center", fontsize=8, color="#555")

fig.savefig(OUT_PNG, dpi=200, facecolor="white")
fig.savefig(OUT_SVG, facecolor="white")
print(f"wrote {OUT_PNG}\nwrote {OUT_SVG}")
