"""Render the RAG system architecture diagram to docs/architecture.png.

Run:  python docs/make_architecture.py
Pure matplotlib (no graphviz needed) so it works in this project's venv.
"""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "architecture.png"

INGEST = "#dbeafe"   # light blue
INGEST_E = "#3b82f6"
QUERY = "#dcfce7"    # light green
QUERY_E = "#22c55e"
STORE = "#fde68a"    # amber (shared)
STORE_E = "#d97706"


def box(ax, x, y, text, fc, ec, w=2.05, h=1.15):
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        linewidth=1.8, facecolor=fc, edgecolor=ec, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=8.5, zorder=4)


def arrow(ax, p1, p2, color="#555", ls="-", lw=2.0, rad=0.0, label=None, dy=0.18):
    ax.annotate("", xy=p2, xytext=p1, zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                                linestyle=ls, connectionstyle=f"arc3,rad={rad}",
                                shrinkA=2, shrinkB=2))
    if label:
        ax.text((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + dy, label,
                fontsize=7.5, color=color, ha="center", style="italic")


fig = Figure(figsize=(13.5, 7.2))
ax = fig.subplots()
ax.set_xlim(0, 13.5); ax.set_ylim(0, 7.2); ax.axis("off")

ax.text(6.75, 6.9, "Local RAG System — Architecture & Data Flow",
        ha="center", fontsize=14, fontweight="bold")

# phase background bands
ax.add_patch(FancyBboxPatch((0.2, 4.55), 10.0, 1.7, boxstyle="round,pad=0.02",
             facecolor="#eff6ff", edgecolor="none", zorder=0))
ax.add_patch(FancyBboxPatch((0.2, 0.55), 13.0, 1.7, boxstyle="round,pad=0.02",
             facecolor="#f0fdf4", edgecolor="none", zorder=0))
ax.text(0.45, 6.05, "①  INGESTION — offline, once per corpus  ·  src/ingest.py",
        fontsize=9.5, fontweight="bold", color=INGEST_E)
ax.text(0.45, 2.05, "②  QUERY — every question  ·  app.py + src/rag.py",
        fontsize=9.5, fontweight="bold", color=QUERY_E)

# --- Ingestion row (y = 5.4) ---
yi = 5.4
ix = [1.5, 3.9, 6.3, 8.7]
box(ax, ix[0], yi, "PDF files\ndata/pdfs/", INGEST, INGEST_E)
box(ax, ix[1], yi, "PyPDFLoader\ntext + page no.", INGEST, INGEST_E)
box(ax, ix[2], yi, "Text Splitter\n800 / 100 overlap", INGEST, INGEST_E)
box(ax, ix[3], yi, "Embeddings\nnomic-embed-text\n768-dim", INGEST, INGEST_E)
for a, b in zip(ix, ix[1:]):
    arrow(ax, (a + 1.05, yi), (b - 1.05, yi), color=INGEST_E)

# --- Shared store ---
box(ax, 11.7, 3.5, "ChromaDB\nchroma_db/\nvectors + text\n+ metadata",
    STORE, STORE_E, w=2.4, h=1.7)
arrow(ax, (ix[3] + 1.05, yi - 0.2), (10.6, 4.05), color=STORE_E,
      label="index / write", rad=-0.15, dy=0.12)

# --- Query row (y = 1.4) ---
yq = 1.4
qx = [1.5, 3.9, 6.3, 8.7, 11.7]
box(ax, qx[0], yq, "Question\nStreamlit / CLI", QUERY, QUERY_E)
box(ax, qx[1], yq, "Embed query\n(SAME model)", QUERY, QUERY_E)
box(ax, qx[2], yq, "Similarity search\ntop-k = 4", QUERY, QUERY_E)
box(ax, qx[3], yq, "Prompt + LLM\nllama3.2:3b · t=0.1", QUERY, QUERY_E)
box(ax, qx[4], yq, "Answer\n+ source pages", QUERY, QUERY_E)
for a, b in zip(qx, qx[1:]):
    arrow(ax, (a + 1.05, yq), (b - 1.05, yq), color=QUERY_E)

# store -> retrieve (read path)
arrow(ax, (10.7, 3.1), (qx[2], yq + 0.6), color=STORE_E, ls=(0, (4, 3)),
      label="top-k chunks (read)", rad=0.25, dy=0.12)

fig.tight_layout()
fig.savefig(OUT, dpi=130, bbox_inches="tight")
print(f"wrote {OUT}")
