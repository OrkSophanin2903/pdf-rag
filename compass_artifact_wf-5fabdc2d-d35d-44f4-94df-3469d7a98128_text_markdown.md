# Build Blueprint: A Fully Free & Local "Chat With Your PDF" RAG System (DICHI Academy Final Project)

## TL;DR
- **Build it with Ollama + LangChain + ChromaDB + Streamlit, all local and free.** Run a small chat model (Llama 3.2 3B or Qwen2.5 3B) plus the `nomic-embed-text` embedding model through Ollama, store chunk vectors in a persistent ChromaDB folder, orchestrate load→split→embed→retrieve→generate with LangChain, and wrap it in a Streamlit chat UI. This entire stack runs offline after the one-time model download and needs no paid API keys.
- **On an 8–16 GB laptop, a 3B model at Q4_K_M quantization (~2 GB) gives usable speed (roughly 10–30 tokens/sec on CPU).** Keep chunks ~500–1000 characters with ~10–20% overlap, retrieve top-k (k=4–5), and force the model to answer only from retrieved context to suppress hallucination.
- **For the "Model Evaluation" requirement, evaluate retrieval and generation separately** using a small hand-built question set: retrieval metrics (Hit Rate@k, MRR, Recall@k) plus RAGAS answer-quality metrics (faithfulness, answer relevancy, context precision, context recall). This replaces classic accuracy/F1 from supervised ML and is the correct academic framing.

## Key Findings

1. **The recommended beginner stack is Ollama (runtime) + a 3B model + nomic-embed-text (embeddings) + ChromaDB (vector store) + LangChain (orchestration) + Streamlit (UI).** Every component is free, open-source, and runs locally. This is the single most-documented local RAG combination, which matters for a student who needs tutorials and troubleshooting help.
2. **Ollama is the easiest runtime for a student who will write Python code.** It installs in minutes, exposes an OpenAI-compatible REST API on `localhost:11434`, and uses one-line `ollama pull` / `ollama run` commands. LM Studio or GPT4All are good GUI alternatives, but Ollama integrates most cleanly with LangChain.
3. **Hardware reality:** A 7B model at Q4_K_M needs ~4–6 GB RAM/VRAM; a 3B model needs ~2–3 GB. CPU-only inference is viable for 3B–7B models (Llama 3.2 3B requires ~6 GB RAM quantized). 8 GB RAM is the practical floor; 16 GB is comfortable. Apple Silicon Macs are notably fast due to unified memory.
4. **Embeddings: use `nomic-embed-text` via Ollama (768-dim) as the default; `all-MiniLM-L6-v2` (384-dim, ~46 MB) when you need maximum speed/minimum size.** Nomic scores higher on retrieval benchmarks — nomic-embed-text-v1 (137M parameters) scores 62.39 average on the short-context MTEB benchmark, beating OpenAI's text-embedding-ada-002 (60.99) and text-embedding-3-small (62.26), per Nussbaum et al. 2024 (arXiv:2402.01613), which describes it as "the first fully reproducible… 8192 context length English text embedding model that outperforms both OpenAI Ada-002 and OpenAI text-embedding-3-small on the short-context MTEB benchmark." MiniLM is much smaller and faster (~22.7M parameters, encodes ~14,000 sentences/sec on a standard CPU).
5. **ChromaDB is the best vector store for a beginner** — pure-Python, `pip install chromadb`, persists to a local folder via `PersistentClient`, integrates natively with LangChain. FAISS is faster but lower-level (no metadata/persistence niceties); Qdrant/LanceDB are excellent but add complexity.
6. **Critical version gotcha (2025–2026):** Many tutorials use deprecated imports. Use `from langchain_ollama import ChatOllama, OllamaEmbeddings` and `from langchain_chroma import Chroma`, NOT the old `langchain_community.llms.Ollama` / `langchain_community.vectorstores.Chroma`.
7. **EDA and "data preparation" look different for unstructured documents.** Instead of tabular stats, show corpus statistics (page/token counts), chunk-length distributions, and a UMAP/t-SNE 2D plot of chunk embeddings — this satisfies the EDA project step meaningfully.

## Details

### 1. Architecture Overview — How a Local RAG Pipeline Works End to End

RAG (Retrieval-Augmented Generation) connects a language model to your own documents so it answers from retrieved evidence instead of guessing from training data. This reduces hallucination, requires no fine-tuning, and lets you cite sources.

**Conceptual flow (two phases):**

```
INGESTION (offline, run once per document set)
  PDF file
    → [PDF Parser] extract raw text (+ page numbers, metadata)
    → [Text Splitter] break into overlapping chunks (~500–1000 chars)
    → [Embedding Model] convert each chunk to a vector (e.g., 768 numbers)
    → [Vector Store] save vectors + text + metadata to disk (ChromaDB)

QUERY (online, every question)
  User question
    → [Embedding Model] embed the question (SAME model as ingestion)
    → [Vector Store] similarity search → top-k most similar chunks
    → [Prompt Builder] stuff chunks + question into a prompt template
    → [Local LLM] generate a grounded answer (+ show source chunks)
    → Streamlit chat UI displays answer and citations
```

The key insight: **retrieval quality sets the ceiling on answer quality.** If the right chunk never makes it into the prompt, the model will hallucinate. Both phases must use the *same* embedding model, or the vectors are not comparable.

### 2. Free/Local Tooling Recommendations & Comparisons

**Local LLM runtimes:**

| Runtime | Interface | Best for | Notes |
|---|---|---|---|
| **Ollama** ⭐ | CLI + REST API | Students who code in Python | Easiest pull/run; OpenAI-compatible API on port 11434; MIT, no telemetry; integrates with LangChain via `langchain-ollama` |
| LM Studio | GUI | Beginners who want to click, not type | Polished model browser; closed-source; local server on port 1234 |
| GPT4All | GUI | Absolute beginners; built-in "LocalDocs" chat | Easiest install; slower; no function calling |
| llama.cpp | CLI/library | Maximum control/speed; low-end edge | The engine under all the above; ~5–10 tok/s for 7B on CPU |
| Jan | GUI | Privacy-focused, fully offline | Open-source LM Studio alternative |

All of them use **llama.cpp** and the **GGUF** model format under the hood, so models are interchangeable. **Recommendation: Ollama** — the convenience of `ollama pull` + a clean REST API outweighs llama.cpp's small (~6–11%) speed edge.

**Recommended small open models (run on modest consumer hardware):**

| Model | Pull command | Params | ~Download (Q4) | Notes |
|---|---|---|---|---|
| Llama 3.2 3B ⭐ | `ollama pull llama3.2:3b` | 3B | ~2.0 GB | Best all-rounder starting point; huge community |
| Qwen2.5 3B | `ollama pull qwen2.5:3b` | 3B | ~1.9 GB | Strong, multilingual, 128K context |
| Phi-4-mini | `ollama pull phi4-mini` | 3.8B | ~2.5 GB | Microsoft; strong reasoning per parameter |
| Gemma 3 4B | `ollama pull gemma3:4b` | 4B | ~3.3 GB | Google; 128K context; needs Ollama ≥ 0.6 |
| Mistral 7B | `ollama pull mistral` | 7B | ~4.1 GB | Higher quality if you have 8 GB+ free RAM |

For the smallest hardware, Llama 3.2 3B at Q4_K_M is the sweet spot.

**Embedding models (local, free):**

| Model | Dims | Context | Size | Notes |
|---|---|---|---|---|
| **nomic-embed-text** ⭐ | 768 | 8192 (model) / 2048 (Ollama default GGUF) | ~274 MB | `ollama pull nomic-embed-text`; best quality/size balance |
| all-MiniLM-L6-v2 | 384 | 256 tokens | ~46 MB (~22.7M params) | Fastest (~14,000 sentences/sec on CPU); via sentence-transformers or `ollama pull all-minilm` |
| mxbai-embed-large | 1024 | — | ~670 MB | Higher quality, heavier |
| bge-m3 | — | — | ~1.2 GB | Multilingual, heavier |

**Important nuance:** Nomic's 8192-token context is built by first training a 2048-token BERT base ("nomic-bert-2048") then extending it via rotary positional embeddings and dynamic NTK interpolation up to 8192 (Nussbaum et al. 2024, arXiv:2402.01613). The GGUF packaged on Ollama defaults to 2048 tokens — set `num_ctx` if you need the longer window. For a beginner with ~500–1000 char chunks this is a non-issue.

**Vector databases (free, local):**

| Store | Setup | Persistence | Best for |
|---|---|---|---|
| **ChromaDB** ⭐ | `pip install chromadb` | `PersistentClient(path=...)` → folder | Learning/prototyping; native LangChain integration |
| FAISS | `pip install faiss-cpu` | Manual save/load | Maximum speed; lower-level, no built-in metadata DB |
| Qdrant (local) | Docker or `qdrant-client` | Yes | Production-grade filtering; more moving parts |
| LanceDB | `pip install lancedb` | Embedded, on-disk | Edge/offline; newer |

**Recommendation: ChromaDB** for a beginner — easiest, persists to disk, scales to millions of vectors on one machine, and a 16 GB system handles tens of thousands of chunks at sub-second query speed.

**Orchestration frameworks:**
- **LangChain** ⭐ — most popular, modular, huge tutorial ecosystem, best for a learning project that may grow (agents, memory). Steeper learning curve but the most copy-paste help online.
- **LlamaIndex** — gentler learning curve, retrieval-first, "batteries-included" for pure RAG; ideal if the project is *only* document Q&A.
- **From scratch** — most educational; you write embed/search/prompt yourself with `chromadb` + `ollama` Python clients. Great for demonstrating understanding, but more code to debug.

Recommendation: **LangChain** for the main build (most documented), but understand the from-scratch flow so you can explain every step in your report.

**PDF parsing libraries:**

| Library | Strength | Weakness |
|---|---|---|
| **PyMuPDF / pymupdf4llm** ⭐ | Fastest — 8–12× faster than pdfplumber on plain text (~180 pages/sec vs ~18 pages/sec on pdfmux's 2026 benchmark); Markdown output for LLMs; auto-OCR in pymupdf4llm | AGPL-3.0 (fine for a student project; commercial licenses are costly) |
| pypdf | Simple, pure-Python, MIT | Occasional spacing artifacts; weak tables |
| pdfplumber | Best table extraction (MIT) | Slow; no OCR |
| Unstructured | Semantic chunks across many formats | Heavier dependency |

A DocLayNet study of 10 parsers (Sharma et al., arXiv:2410.09871) found PyMuPDF and pypdfium led text-extraction F1, scoring 0.973 and 0.969 respectively on Patent documents — confirming PyMuPDF as a strong default. For scanned PDFs, add OCR (Tesseract via `pytesseract`, or `pymupdf4llm` which auto-OCRs pages with no text layer). For table-heavy financial PDFs, use pdfplumber or Camelot for the tables specifically.

**UI frameworks:**
- **Streamlit** ⭐ (the brief specifies it) — best for combining a chat interface with data dashboards/visualizations (perfect for showing your EDA charts in the same app). `st.file_uploader`, `st.chat_input`, `st.chat_message`, `st.session_state`.
- Gradio — fastest path to a demo; great for ML model demos.
- Chainlit — most purpose-built for chat with native streaming, source display, and observability.

Use **Streamlit** — it satisfies the brief and lets you show evaluation charts and the chat UI together.

### 3. Recommended Concrete Stack (8–16 GB laptop, CPU-only or modest GPU)

**Primary recommended stack:**
- Runtime: **Ollama**
- Chat model: **Llama 3.2 3B** (`llama3.2:3b`, Q4_K_M, ~2 GB)
- Embeddings: **nomic-embed-text** (768-dim)
- Vector store: **ChromaDB** (persistent, local folder)
- Orchestration: **LangChain** (`langchain-ollama`, `langchain-chroma`)
- PDF parsing: **PyPDFLoader** (pypdf) for digital PDFs; **PyMuPDFLoader/pymupdf4llm** if you need tables/OCR
- UI: **Streamlit**

**Lighter alternative (very limited hardware, e.g., 8 GB RAM / older CPU):**
- Chat model: a 1B model (`llama3.2:1b`) or `qwen2.5:1.5b`
- Embeddings: **all-MiniLM-L6-v2** (384-dim, ~46 MB, via sentence-transformers — no Ollama needed for embeddings)
- Vector store: ChromaDB or FAISS
- Keep `k` small (3) and chunk size modest

Justification: 3B Q4 models fit in ~2–3 GB and run at usable speed on CPU; ChromaDB needs no server; everything works offline after the initial download — important for intermittent internet.

### 4. Step-by-Step Build Plan

**Project structure:**
```
pdf-rag/
├── data/
│   └── pdfs/              # source PDFs
├── chroma_db/             # persistent vector store (auto-created)
├── src/
│   ├── ingest.py          # load → split → embed → store
│   ├── rag.py             # retriever + prompt + LLM chain
│   └── eval.py            # retrieval + RAGAS evaluation
├── app.py                 # Streamlit chat UI
├── requirements.txt
└── README.md
```

**Setup / installation:**
```bash
# 1. Install Ollama from ollama.com, then pull models:
ollama pull llama3.2:3b
ollama pull nomic-embed-text

# 2. Python environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -U langchain-ollama langchain-chroma langchain-community \
               langchain-text-splitters pypdf chromadb streamlit \
               ragas datasets sentence-transformers umap-learn matplotlib
```

**Stage 1 — Load & chunk (`ingest.py`):**
```python
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

loader = PyPDFLoader("data/pdfs/report.pdf")
pages = loader.load()                      # one Document per page, with metadata

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800, chunk_overlap=100,
    separators=["\n\n", "\n", ". ", " ", ""],
)
chunks = splitter.split_documents(pages)
```

**Stage 2 — Embed & index:**
```python
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

embeddings = OllamaEmbeddings(model="nomic-embed-text")   # 768-dim
vector_store = Chroma(
    collection_name="pdf_chat",
    embedding_function=embeddings,
    persist_directory="./chroma_db",
)
vector_store.add_documents(chunks)        # vectors persist to disk
```

**Stage 3 — Retrieve, prompt & generate (`rag.py`):**
```python
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

llm = ChatOllama(model="llama3.2:3b", temperature=0.1)
retriever = vector_store.as_retriever(search_kwargs={"k": 4})

prompt = ChatPromptTemplate.from_template(
    "Answer the question using ONLY the context below. "
    "If the answer is not in the context, say you don't know.\n\n"
    "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
)

def format_docs(docs): return "\n\n".join(d.page_content for d in docs)

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt | llm | StrOutputParser()
)
print(chain.invoke("What was total revenue in 2024?"))
```

**Stage 4 — Streamlit chat UI (`app.py`):**
```python
import streamlit as st
from rag import chain, retriever            # import your pipeline

st.title("📄 Chat with your PDF")
if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    st.chat_message(m["role"]).markdown(m["content"])

if q := st.chat_input("Ask a question about the document"):
    st.chat_message("user").markdown(q)
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("assistant"):
        answer = chain.invoke(q)
        st.markdown(answer)
        with st.expander("Sources"):
            for d in retriever.invoke(q):
                st.caption(f"p.{d.metadata.get('page')}: {d.page_content[:200]}…")
    st.session_state.messages.append({"role": "assistant", "content": answer})
```
Run with `streamlit run app.py`. Use `st.file_uploader` to let users upload their own PDF and re-run ingestion on the fly.

**Deprecated imports to avoid** (common in old tutorials): `from langchain_community.llms import Ollama`, `from langchain.embeddings import OllamaEmbeddings`, `from langchain_community.vectorstores import Chroma`, `from langchain.text_splitter import RecursiveCharacterTextSplitter`. Note that `ChatOllama` is the recommended chat class; `OllamaLLM` still exists in `langchain_ollama` but is now labeled "(Legacy)" on the official provider page.

### 5. Dataset / Document Choices

Pick a corpus that produces a compelling, demoable Q&A experience:
- **Financial reports (SEC 10-K filings)** — download free from SEC EDGAR. Great for "What was revenue in FY2024?" demos; FinanceBench is a benchmark dataset built on these. Note: dense tables are hard for naive RAG (good to discuss as a limitation).
- **Research papers** — arXiv, which surpassed 2 million articles by the end of 2021 with a submission rate of about 24,000 new articles per month as of November 2024; full PDFs are free. Use a handful of ML papers; relatable for an ML course.
- **Legal/policy documents** — public laws (e.g., from government sites), policy PDFs. Long, structured, good for retrieval demos.
- **Textbooks / public-domain books** — Project Gutenberg (copyright-expired) via Hugging Face datasets.

**Where to find free document datasets:** Hugging Face Datasets (arXiv, Project Gutenberg, Common Corpus which includes SEC/legal docs), Kaggle (Cornell arXiv dataset), SEC EDGAR. For a focused demo, **5–20 PDFs is plenty** — start small, expand once retrieval looks good.

### 6. Evaluation (the "Model Evaluation" requirement)

**Why RAG evaluation differs from classic supervised ML:** There is no single train/test accuracy or F1. RAG has two stages — retrieval and generation — and the output is free-text, not a label. You evaluate them separately, and you usually lack a large labeled test set. The academic-honest approach: **build a small "golden" question set yourself** (10–30 questions where you know the answer and the source page), then measure both stages.

**Retrieval metrics (do the right chunks come back?):**
- **Hit Rate@k** — fraction of questions where at least one relevant chunk is in the top-k. Simplest; great for debugging.
- **MRR (Mean Reciprocal Rank)** — how high the first relevant chunk ranks (1.0 if always rank 1). Good for tuning chunking/reranking.
- **Recall@k / Precision@k** — completeness vs. noise of retrieved set.
- LlamaIndex's `RetrievalEvaluator` computes Hit Rate and MRR directly; BEIR-style evaluators add Recall/Precision/NDCG.

**Answer-quality metrics (RAGAS — reference-free, designed for RAG):**
- **Faithfulness** — fraction of claims in the answer supported by the retrieved context (measures hallucination; does NOT measure correctness).
- **Answer Relevancy** — how well the answer addresses the question.
- **Context Precision** — are relevant chunks ranked high?
- **Context Recall** — did retrieval cover all needed info (the one metric that uses ground-truth answers)?

**Run RAGAS fully locally with your Ollama model as the judge:**
```python
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision
# wrap your local Ollama LLM + embeddings via LangchainLLMWrapper / point
# ragas at http://localhost:11434/v1, then evaluate(dataset, metrics=[...])
```
RAGAS integrates with LangChain/LlamaIndex and can wrap a local Ollama model (`LangchainLLMWrapper`), so no paid API is needed. RAGAS can also auto-generate a test set from your documents.

**Practical demonstration for the project:** (1) build a 15-question golden set; (2) report Hit Rate@k and MRR; (3) report RAGAS faithfulness/relevancy/context-precision/recall; (4) run an **ablation** — e.g., chunk size 500 vs 1000, or k=3 vs k=5 — and show a bar chart of how metrics change. This demonstrates "appropriate metrics" and "interpret results." Always pair the numbers with qualitative analysis (inspect low-scoring queries).

### 7. Common Pitfalls & Fixes

| Pitfall | Symptom | Fix |
|---|---|---|
| **Chunks too small** | Answers fragmented, context torn | Increase chunk_size to 800–1000; add 10–20% overlap |
| **Chunks too large** | Retrieval pulls noise, dilutes answer | Decrease size; use recursive splitting on natural boundaries |
| **Hallucination** | Confident wrong answers | Prompt model to answer only from context + say "I don't know"; set temperature ~0.1; require source display |
| **Poor retrieval** | Right answer exists but not retrieved | Same embedding model for ingest+query; tune k; add a reranker; clean PDF text |
| **Slow inference** | Long waits per answer | Use 3B Q4 model; reduce k and context; fit model in RAM/VRAM |
| **Context window overflow** | Truncated/ignored context ("lost in the middle") | Retrieve fewer, better chunks (k=4–5); keep chunks tight |
| **Tables/scanned PDFs** | Empty or garbled text | Use pdfplumber/Camelot for tables; OCR (Tesseract/pymupdf4llm) for scans |
| **Embedding mismatch** | Search returns nonsense after a model change | Re-index when you change embedding models; never mix vectors from two models in one collection |
| **Deprecated imports** | `ImportError`/deprecation warnings | Use `langchain_ollama`, `langchain_chroma` packages |
| **Re-running ingestion** | "Collection already exists" / duplicates | Use `get_or_create`, or delete `chroma_db/` when re-indexing |

### 8. Mapping to the Assignment Lifecycle

| Step | What to do for a RAG project | Concrete deliverable |
|---|---|---|
| **1. Problem Definition** | Frame as: "Enable natural-language Q&A over a document collection to save time vs. manual reading; fully local for privacy/cost." State scope (e.g., financial 10-Ks) and success criteria (faithfulness ≥ 0.8, Hit Rate@4 ≥ 0.9). | Problem statement + objectives |
| **2. Data Collection & Understanding** | Gather the PDF corpus (SEC EDGAR / arXiv / Gutenberg). Document source, license, count, topics. | Corpus inventory table |
| **3. Data Preparation** | Parse PDFs → clean text → chunk with overlap → embed → index in ChromaDB. (This is the RAG analog of feature engineering.) | Ingestion pipeline + chunk count |
| **4. Exploratory Data Analysis** | *Different from tabular EDA:* show **corpus statistics** (pages, words/doc, tokens), **chunk-length distribution** (histogram), word/topic frequency, and a **UMAP or t-SNE 2D plot of chunk embeddings** colored by document — reveals topic clusters and embedding-space structure. Optionally plot a query next to its nearest chunks. | EDA notebook + charts |
| **5. Model Development** | Build the retrieve→prompt→generate chain with Ollama + LangChain; choose model, embedding model, k, prompt template. | Working RAG pipeline |
| **6. Model Evaluation** | Retrieval metrics (Hit Rate@k, MRR, Recall@k) + RAGAS (faithfulness, answer relevancy, context precision/recall) on a golden question set; ablation study. | Metrics table + ablation chart + interpretation |
| **7. Deployment / Demonstration** | Streamlit app: upload PDF, chat, show answers + source citations. Runs locally/offline. | `streamlit run app.py` demo |
| **8. Business Recommendation** | Interpret results: where the system is reliable (factual lookups) vs. risky (tables, multi-hop). Recommend use cases, guardrails (refuse on low retrieval confidence, always cite), and next steps (reranking, larger model, OCR for scans). | Recommendations section |

**Key framing point for the report:** explicitly note that EDA and data preparation for *unstructured documents* are about corpus/chunk/embedding analysis, not row/column statistics — and that RAG evaluation decomposes into retrieval + generation rather than a single supervised accuracy score. Making this distinction explicit shows the grader you understand why the lifecycle adapts to this problem type.

## Recommendations

**Stage 1 — Get a minimal end-to-end pipeline working first (week 1):**
1. Install Ollama; `ollama pull llama3.2:3b` and `ollama pull nomic-embed-text`.
2. Build `ingest.py` and `rag.py` on **one** PDF with default settings (chunk 800/overlap 100, k=4). Confirm you get a grounded answer in the terminal before touching the UI.
3. Benchmark: time a few queries. If a 3B model is too slow on your machine, drop to `llama3.2:1b`; if you have 16 GB+, try `mistral:7b` for quality.

**Stage 2 — Add the corpus, UI, and EDA (week 2):**
4. Expand to 5–20 PDFs. Add `st.file_uploader` to `app.py`.
5. Produce EDA charts: chunk-length histogram + UMAP plot of embeddings. These double as figures for the EDA project step.

**Stage 3 — Evaluate and tune (week 3):**
6. Write 15–30 golden questions with known answers/source pages.
7. Compute Hit Rate@k + MRR; run RAGAS with your local model as judge.
8. Run **one ablation** (chunk size or k) and chart the metric change. Interpret it.

**Stage 4 — Polish & write up (week 4):**
9. Add source citations and a low-confidence refusal guardrail.
10. Write the report mapping each lifecycle step (table above).

**Thresholds that should change your decisions:**
- If **Hit Rate@4 < 0.8** → retrieval is the bottleneck: fix chunking, try a better embedding model (mxbai-embed-large), or add a reranker. Do this *before* touching the LLM.
- If retrieval is good but **faithfulness < 0.7** → generation problem: lower temperature, tighten the prompt, or use a slightly larger model.
- If **inference > ~30 s/answer** → reduce model size, reduce k, or reduce chunk size/context.
- If documents are **scanned or table-heavy** → add OCR / dedicated table extraction before expecting good answers.

## Caveats
- **Performance numbers are hardware-dependent and approximate.** Token/sec figures (e.g., 10–30 tok/s for 3B on CPU) and model download sizes (Q4_K_M defaults) vary by machine, quantization, and Ollama version; run `ollama show <model>` and check ollama.com/library for exact current sizes.
- **`nomic-embed-text` context length conflict:** the model supports 8192 tokens, but the GGUF packaged on Ollama defaults to 2048 — relevant only if you use very large chunks.
- **RAGAS uses an LLM as judge.** With a small local 3B model as the judge, scores are noisier and less reliable than with a large model; treat them as directional signals and pair with manual inspection. This is a legitimate limitation to state in your report.
- **Library churn is real.** LangChain/Ollama/Chroma/RAGAS APIs change frequently; pin versions in `requirements.txt` and prefer official docs over older blog tutorials. Some cited tutorials mix deprecated imports.
- **Tables, charts, and scanned pages** remain genuinely hard for naive local RAG; don't over-promise on financial-statement numerics without dedicated table handling.
- A few sources cited are vendor blogs/Medium posts; the core architecture, version, and metric facts were cross-checked against official documentation (Ollama, LangChain, ChromaDB, RAGAS, LlamaIndex, PyMuPDF) and primary sources (e.g., the Nomic Embed paper, arXiv:2402.01613; the DocLayNet parser study, arXiv:2410.09871).