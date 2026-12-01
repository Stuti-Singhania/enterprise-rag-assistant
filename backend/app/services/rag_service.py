"""End-to-end Retrieval-Augmented Generation service."""

from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from backend.app.rag.vector_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_PERSIST_DIRECTORY,
    DEFAULT_SEARCH_K,
)
from backend.app.services.llm_service import (
    FALLBACK_ANSWER,
    generate_answer,
)
from backend.app.services.retrieval_service import (
    extract_sources,
    format_retrieved_context,
    retrieve_documents,
)


def answer_question(
    question: str,
    *,
    embedding_function: Embeddings | None = None,
    llm: BaseChatModel | None = None,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    top_k: int = DEFAULT_SEARCH_K,
    metadata_filter: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Answer a question using retrieved enterprise documents.

    Workflow:
        1. Retrieve relevant document chunks.
        2. Format the retrieved context.
        3. Generate a grounded answer using the LLM.
        4. Extract unique source references.

    Returns:
        A dictionary containing the question, answer, sources,
        and number of retrieved chunks.

    An LLM and embedding function can be injected for testing.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")

    normalized_question = question.strip()

    # Stage 1: Retrieve relevant documents.
    retrieved_documents = retrieve_documents(
        query=normalized_question,
        embedding_function=embedding_function,
        persist_directory=persist_directory,
        collection_name=collection_name,
        k=top_k,
        metadata_filter=metadata_filter,
    )

    # Stage 2: Handle empty retrieval without calling the LLM.
    if not retrieved_documents:
        return {
            "question": normalized_question,
            "answer": FALLBACK_ANSWER,
            "sources": [],
            "retrieved_chunks": 0,
        }

    # Stage 3: Construct context with source information.
    context = format_retrieved_context(retrieved_documents)

    if not context.strip():
        return {
            "question": normalized_question,
            "answer": FALLBACK_ANSWER,
            "sources": [],
            "retrieved_chunks": 0,
        }

    # Stage 4: Generate an answer using retrieved context only.
    answer = generate_answer(
        question=normalized_question,
        context=context,
        llm=llm,
    )

    # Stage 5: Extract unique source references.
    sources = extract_sources(retrieved_documents)

    return {
        "question": normalized_question,
        "answer": answer,
        "sources": sources,
        "retrieved_chunks": len(retrieved_documents),
    }
