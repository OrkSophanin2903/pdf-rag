### 1. System Requirements and Setup

To run a responsive system, a laptop with **8–16 GB of RAM** is recommended. A 3B parameter model (like Llama 3.2 3B) typically requires about 2–3 GB of RAM when quantized, making it viable even for CPU-only inference.

> **Install Ollama**: Download it from the official site and pull the necessary models via your terminal:<br>
> `ollama pull llama3.2:3b` (for the chat model)<br>
> `ollama pull nomic-embed-text` (for creating text embeddings)

> **Python Environment**: Install the modern LangChain packages to avoid deprecated imports:<br>
> `pip install langchain-ollama langchain-chroma langchain-community langchain-text-splitters pypdf chromadb streamlit`

### Project Structure

```
pdf-rag/
├── data/
│    └── pdfs/               # source PDFs
├── chroma_db/               # persistent vector store (auto-created)
├── src/
│    ├── ingest.py           # load → split → embed → store
│    ├── rag.py              # retriever + prompt + LLM chain
│    └── eval.py             # retrieval + RAGAS evaluation
├── app.py                   # Streamlit chat UI
├── requirements.txt
└── README.md

```
