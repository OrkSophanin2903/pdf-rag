import hashlib
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- Configuration (shared with rag.py so retrieval reads the same store) ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = PROJECT_ROOT / "data" / "pdfs"
PERSIST_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "pdf_chat"
EMBED_MODEL = "nomic-embed-text"  # 768-dim


def get_embeddings():
    """Embedding model — must be the SAME for ingest and query."""
    return OllamaEmbeddings(model=EMBED_MODEL)


def get_vector_store(embeddings=None):
    """Open (or create) the persistent Chroma collection."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings or get_embeddings(),
        persist_directory=str(PERSIST_DIR),
    )


def count_documents(vector_store=None):
    """Number of chunks currently stored (0 if nothing has been ingested)."""
    store = vector_store or get_vector_store()
    return store._collection.count()


def chunk_pdfs(pdf_paths):
    """Load the given PDF files and split them into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = []
    for path in pdf_paths:
        pages = PyPDFLoader(str(path)).load()  # one Document per page, with metadata
        chunks.extend(splitter.split_documents(pages))
    return chunks


def load_and_chunk(pdf_dir=PDF_DIR):
    """Stage 1 — load every PDF in pdf_dir and split them into overlapping chunks."""
    pdf_paths = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_paths:
        raise SystemExit(f"No PDFs found in {pdf_dir}. Add at least one .pdf there.")
    print(f"Loaded {len(pdf_paths)} PDF(s) from {pdf_dir}")
    return chunk_pdfs(pdf_paths)


def chunk_id(doc):
    """Deterministic ID so re-running ingest upserts instead of duplicating."""
    source = doc.metadata.get("source", "")
    page = doc.metadata.get("page", "")
    digest = hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest()[:16]
    return f"{source}:{page}:{digest}"


def index_chunks(chunks, vector_store=None):
    """Stage 2 — embed chunks and upsert their vectors into ChromaDB."""
    vector_store = vector_store or get_vector_store()
    ids = [chunk_id(c) for c in chunks]
    vector_store.add_documents(chunks, ids=ids)  # vectors persist to disk
    return len(chunks)


def main():
    chunks = load_and_chunk()
    print(f"Split into {len(chunks)} chunks.")
    index_chunks(chunks)
    print(f"Indexed {len(chunks)} chunks into '{COLLECTION_NAME}' at {PERSIST_DIR}")


if __name__ == "__main__":
    main()
