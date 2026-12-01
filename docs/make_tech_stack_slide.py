"""Slide-ready technology-stack overview (16:9), built from requirements.txt.

Groups the pinned dependencies into six cards (orchestration, local models,
storage, UI, EDA, evaluation) using the same palette as make_slide_flow.py.
Exports a high-DPI PNG (paste as image) and an SVG (stays crisp at any size;
can be ungrouped/edited in PowerPoint / Keynote / Google Slides).

Run:  python docs/make_tech_stack_slide.py
"""

from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
OUT_PNG = HERE / "tech_stack_slide.png"
OUT_SVG = HERE / "tech_stack_slide.svg"

BLUE,   BLUE_E,   BLUE_B   = "#dbeafe", "#3b82f6", "#eff6ff"   # orchestration
GREEN,  GREEN_E,  GREEN_B  = "#dcfce7", "#22c55e", "#f0fdf4"   # local models
AMBER,  AMBER_E,  AMBER_B  = "#fde68a", "#d97706", "#fffbeb"   # storage
TEAL,   TEAL_E,   TEAL_B   = "#ccfbf1", "#0d9488", "#f0fdfa"   # UI
PURPLE, PURPLE_E, PURPLE_B = "#ede9fe", "#8b5cf6", "#f5f3ff"   # EDA
ROSE,   ROSE_E,   ROSE_B   = "#ffe4e6", "#f43f5e", "#fff1f2"   # evaluation


def card(ax, x0, y0, w, h, title, subtitle, items, fc, ec, bc):
    """Rounded card: colored header strip + one line per (package, note).

    An item with an empty package renders as an indented gray sub-note
    continuing the line above it.
    """
    ax.add_patch(FancyBboxPatch((x0, y0), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.1",
                                linewidth=1.6, facecolor=bc, edgecolor=ec, zorder=1))
    ax.add_patch(FancyBboxPatch((x0 + 0.08, y0 + h - 0.62), w - 0.16, 0.54,
                                boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=0, facecolor=fc, edgecolor="none", zorder=2))
    ax.text(x0 + 0.22, y0 + h - 0.28, title, fontsize=11.5, fontweight="bold",
            color=ec, va="center", zorder=3)
    ax.text(x0 + w - 0.2, y0 + h - 0.28, subtitle, fontsize=8, color="#666",
            va="center", ha="right", style="italic", zorder=3)

    avail = h - 0.85
    step = min(avail / max(len(items), 1), 0.62)
    y = y0 + h - 0.78 - (avail - step * len(items)) / 2 - step / 2
    for pkg, note in items:
        if pkg:
            ax.text(x0 + 0.24, y, pkg, fontsize=9.0, family="monospace",
                    fontweight="bold", color="#1e293b", va="center", zorder=3)
            ax.text(x0 + w - 0.22, y, note, fontsize=8.0, color="#555",
                    va="center", ha="right", zorder=3)
        else:
            ax.text(x0 + 0.5, y, note, fontsize=8.0, color="#64748b",
                    va="center", style="italic", zorder=3)
        y -= step


fig = Figure(figsize=(16, 9))
ax = fig.subplots()
ax.set_xlim(0, 16)
ax.set_ylim(0, 9)
ax.axis("off")

ax.text(8, 8.58, "Local PDF-RAG — Technology Stack",
        ha="center", fontsize=17, fontweight="bold")
ax.text(8, 8.16, "Python 3.13 · 100% local (no API keys) · versions pinned in requirements.txt",
        ha="center", fontsize=9, color="#444", style="italic")

CW, CH1, CH2 = 5.0, 3.55, 3.05           # card width, row heights
X = [0.3, 5.5, 10.7]
Y1, Y2 = 4.15, 0.75                      # bottom y of row 1 / row 2

card(ax, X[0], Y1, CW, CH1,
     "Orchestration", "LangChain 1.x",
     [("langchain 1.3.10",              "RAG chains & pipeline"),
      ("langchain-core 1.4.8",          "runnables · prompts"),
      ("langchain-community 0.4.2",     "PyPDFLoader"),
      ("langchain-text-splitters 1.1.2", "800/100 chunking"),
      ("langchain-ollama 1.1.0",        "Ollama integration"),
      ("langchain-chroma 1.1.0",        "Chroma integration")],
     BLUE, BLUE_E, BLUE_B)

card(ax, X[1], Y1, CW, CH1,
     "Local models", "Ollama — system install, not pip",
     [("llama3.2:3b",       "chat LLM · temp 0.1"),
      ("",                  "also reused as the LLM-judge in eval"),
      ("nomic-embed-text",  "768-d embeddings"),
      ("",                  "same embedder for ingest + query")],
     GREEN, GREEN_E, GREEN_B)

card(ax, X[2], Y1, CW, CH1,
     "Storage & documents", "one shared store",
     [("chromadb 1.5.9", "persisted vector store"),
      ("",               "collection “pdf_chat” · chroma_db/"),
      ("pypdf 6.13.3",   "PDF text + page extraction")],
     AMBER, AMBER_E, AMBER_B)

card(ax, X[0], Y2, CW, CH2,
     "UI & reporting", "app.py",
     [("streamlit 1.58.0", "Chat · Evaluation · EDA tabs"),
      ("pandas 3.0.3",     "metrics tables & reports")],
     TEAL, TEAL_E, TEAL_B)

card(ax, X[1], Y2, CW, CH2,
     "EDA", "src/eda.py",
     [("numpy 2.4.6",        "corpus stats"),
      ("matplotlib 3.11.0",  "charts → eda_output/"),
      ("scikit-learn 1.9.0", "PCA fallback"),
      ("umap-learn 0.5.12",  "2-D embedding map")],
     PURPLE, PURPLE_E, PURPLE_B)

card(ax, X[2], Y2, CW, CH2,
     "Evaluation", "src/eval.py",
     [("pure Python",  "HitRate · MRR · Recall · Precision"),
      ("local judge",  "answer quality via llama3.2"),
      ("ragas — not used", "0.4.3 breaks on LangChain 1.x")],
     ROSE, ROSE_E, ROSE_B)

ax.text(8, 0.32,
        "Everything runs on one machine:  Ollama serves the models  ·  ChromaDB persists to disk  ·  "
        "Streamlit is the only UI dependency",
        ha="center", fontsize=8, color="#555")

fig.savefig(OUT_PNG, dpi=200, facecolor="white")
fig.savefig(OUT_SVG, facecolor="white")
print(f"wrote {OUT_PNG}\nwrote {OUT_SVG}")
