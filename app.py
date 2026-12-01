import sys
from pathlib import Path

# Make the modules in src/ importable regardless of where Streamlit is launched.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd
import streamlit as st

import eda
import eval as evaluation  # src/eval.py — aliased to avoid the builtin name
from ingest import PDF_DIR, chunk_pdfs, count_documents, index_chunks
from rag import answer_question, get_llm, get_retriever

st.set_page_config(page_title="Chat with your PDF", page_icon="📄", layout="wide")
st.title("📄 Chat with your PDF")


@st.cache_resource
def load_pipeline():
    """Build the retriever + LLM once and reuse them across reruns."""
    return get_retriever(), get_llm()


def ingest_uploads(uploaded_files, vector_store):
    """Save uploaded PDFs into data/pdfs/ and index them into the live store."""
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for uf in uploaded_files:
        dest = PDF_DIR / Path(uf.name).name  # basename only — keep writes inside PDF_DIR
        dest.write_bytes(uf.getbuffer())
        paths.append(dest)
    return index_chunks(chunk_pdfs(paths), vector_store)


retriever, llm = load_pipeline()

# --- Sidebar: upload & index more PDFs on the fly ---
with st.sidebar:
    st.header("📥 Add PDFs")
    uploads = st.file_uploader(
        "Upload PDF(s) to index", type="pdf", accept_multiple_files=True
    )
    if uploads and st.button("Ingest uploaded PDFs"):
        with st.spinner(f"Indexing {len(uploads)} file(s)…"):
            n = ingest_uploads(uploads, retriever.vectorstore)
        st.success(f"Indexed {n} chunks from {len(uploads)} file(s).")
        st.rerun()

if count_documents(retriever.vectorstore) == 0:
    st.warning(
        "Vector store is empty — add PDFs in the sidebar, or run "
        "`python src/ingest.py`, before asking questions."
    )

chat_tab, eval_tab, eda_tab = st.tabs(["💬 Chat", "📊 Evaluation", "🔬 EDA"])


# --------------------------------------------------------------------------- #
# Chat
# --------------------------------------------------------------------------- #
with chat_tab:
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for m in st.session_state.messages:
        st.chat_message(m["role"]).markdown(m["content"])

    if question := st.chat_input("Ask a question about the document"):
        st.chat_message("user").markdown(question)
        st.session_state.messages.append({"role": "user", "content": question})

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                answer, docs = answer_question(question, retriever=retriever, llm=llm)
            st.markdown(answer)
            with st.expander("Sources"):
                for d in docs:
                    page = d.metadata.get("page")
                    st.caption(f"p.{page}: {d.page_content[:200].strip()}…")

        st.session_state.messages.append({"role": "assistant", "content": answer})


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def render_evaluation():
    st.subheader("Model evaluation")

    if not evaluation.GOLDEN_PATH.exists():
        st.info(
            "No golden set found. Copy `data/golden_questions.example.json` to "
            "`data/golden_questions.json` and fill in questions, answers, and "
            "0-based source pages for your PDF."
        )
        return

    try:
        golden = evaluation.load_golden()
    except Exception as e:  # malformed JSON, etc.
        st.error(f"Could not load golden set: {e}")
        return
    st.caption(f"{len(golden)} golden questions loaded from {evaluation.GOLDEN_PATH.name}")

    # --- Retrieval metrics (fast: no LLM) ---
    st.markdown("#### Retrieval metrics — k ablation")
    if st.button("Run retrieval metrics", key="run_retrieval"):
        with st.spinner("Scoring retrieval across k = 3, 4, 5…"):
            data = {k: evaluation.evaluate_retrieval(golden, k=k) for k in (3, 4, 5)}
        df = pd.DataFrame(data).T.rename(
            columns={"hit_rate": "HitRate", "mrr": "MRR",
                     "recall": "Recall", "precision": "Precision"})
        df.index.name = "k"
        st.session_state["retrieval_df"] = df

    if "retrieval_df" in st.session_state:
        df = st.session_state["retrieval_df"]
        st.bar_chart(df)
        st.dataframe(df.style.format("{:.3f}"))

    # --- Answer quality (slow: local LLM judge) ---
    st.markdown("#### Answer quality — local LLM judge (directional only)")
    st.caption("Slow: runs the 3B model several times per question.")
    if st.button("Run answer-quality metrics", key="run_quality"):
        with st.spinner("Generating answers and judging…"):
            averages, rows = evaluation.evaluate_answers(golden)
        st.session_state["answer_avgs"] = averages
        st.session_state["answer_rows"] = rows

    if "answer_avgs" in st.session_state:
        avgs = st.session_state["answer_avgs"]
        c1, c2 = st.columns(2)
        c1.metric("Faithfulness", f"{avgs['faithfulness']:.3f}")
        c2.metric("Answer relevancy", f"{avgs['relevancy']:.3f}")
        if avgs.get("unscored"):
            st.caption(
                f"{avgs['unscored']} question(s) got no usable score from the judge "
                "(blank cells below) — excluded from the averages."
            )
        qdf = pd.DataFrame(st.session_state["answer_rows"])[
            ["question", "faithfulness", "relevancy", "answer"]
        ]
        st.dataframe(qdf)


with eval_tab:
    render_evaluation()


# --------------------------------------------------------------------------- #
# Exploratory Data Analysis
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def compute_eda(doc_count):
    """Cached so the UMAP projection only recomputes when the corpus changes."""
    data = eda.load_indexed_chunks()
    df = eda.chunk_table(data)
    summary = eda.corpus_summary(df)
    words = eda.top_words(data["documents"])
    xy, sources = eda.project_embeddings(data)
    return df, summary, words, xy, sources


def render_eda():
    st.subheader("Exploratory Data Analysis")
    n = count_documents(retriever.vectorstore)
    if n == 0:
        st.info("Vector store is empty — ingest PDFs first to see corpus analysis.")
        return

    with st.spinner("Analyzing corpus…"):
        df, summary, words, xy, sources = compute_eda(n)

    st.markdown(
        f"**{len(df)} chunks** across **{summary.shape[0]} document(s)** · "
        f"median {int(df['chars'].median())} chars/chunk"
    )
    st.dataframe(summary, hide_index=True)

    c1, c2 = st.columns(2)
    c1.pyplot(eda.fig_chunk_lengths(df))
    c2.pyplot(eda.fig_top_words(words))
    st.pyplot(eda.fig_embedding_scatter(xy, sources))


with eda_tab:
    render_eda()
