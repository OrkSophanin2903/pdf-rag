from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from ingest import count_documents, get_vector_store

# --- Configuration ---
CHAT_MODEL = "llama3.2:3b"
TOP_K = 4
TEMPERATURE = 0.1  # low temp → grounded, less creative answers

PROMPT = ChatPromptTemplate.from_template(
    "Answer the question using ONLY the context below. "
    "If the answer is not in the context, say you don't know.\n\n"
    "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
)


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


def get_retriever(k=TOP_K):
    """Retriever over the persisted Chroma collection (same store as ingest)."""
    return get_vector_store().as_retriever(search_kwargs={"k": k})


def get_llm(model=CHAT_MODEL, temperature=TEMPERATURE):
    return ChatOllama(model=model, temperature=temperature)


def answer_question(question, retriever=None, llm=None):
    """Answer a question and return its source docs, using ONE retrieval pass."""
    retriever = retriever or get_retriever()
    llm = llm or get_llm()
    docs = retriever.invoke(question)
    answer = (PROMPT | llm | StrOutputParser()).invoke(
        {"context": format_docs(docs), "question": question}
    )
    return answer, docs


if __name__ == "__main__":
    import sys

    if count_documents() == 0:
        raise SystemExit("Vector store is empty — run `python src/ingest.py` first.")

    question = " ".join(sys.argv[1:]) or "What is this document about?"
    answer, docs = answer_question(question)
    print(f"\nQ: {question}\n\nA: {answer}\n")
    print("Sources:")
    for d in docs:
        print(f"  - p.{d.metadata.get('page')}: {d.page_content[:120].strip()}…")
