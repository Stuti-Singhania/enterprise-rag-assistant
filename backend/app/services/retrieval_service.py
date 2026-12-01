"""Semantic retrieval and source-context utilities."""

from collections.abc import Sequence
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from backend.app.rag.embeddings import get_embeddings
from backend.app.rag.vector_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_PERSIST_DIRECTORY,
    DEFAULT_SEARCH_K,
    create_vector_store,
    search_documents,
)


def retrieve_documents(
    query: str,
    *,
    embedding_function: Embeddings | None = None,
    persist_directory: str = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    k: int = DEFAULT_SEARCH_K,
    metadata_filter: dict[str, Any] | None = None,
) -> list[Document]:
    """
    Retrieve relevant documents from the persistent ChromaDB collection.

    The embedding function must be compatible with the model used
    when the documents were ingested.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")

    active_embeddings = (
        embedding_function
        if embedding_function is not None
        else get_embeddings()
    )

    vector_store = create_vector_store(
        embedding_function=active_embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )

    return search_documents(
        vector_store=vector_store,
        query=query,
        k=k,
        metadata_filter=metadata_filter,
    )


def format_retrieved_context(
    documents: Sequence[Document],
) -> str:
    """
    Format retrieved documents into context for an LLM prompt.

    Source filename and page number are included to support citations.
    Absolute server-side file paths are deliberately excluded.
    """
    if not documents:
        return ""

    context_sections = []

    for index, document in enumerate(documents, start=1):
        source = (
            document.metadata.get("file_name")
            or document.metadata.get("source")
            or "Unknown source"
        )

        page = document.metadata.get("page")

        source_label = f"Source: {source}"

        if page is not None:
            source_label += f", Page: {page}"

        context_sections.append(
            f"[{index}] {source_label}\n{document.page_content}"
        )

    return "\n\n".join(context_sections)


def extract_sources(
    documents: Sequence[Document],
) -> list[dict[str, Any]]:
    """
    Extract unique source references in retrieval order.

    Each citation contains a filename and page number.
    Duplicate references are removed.
    """
    sources = []
    seen = set()

    for document in documents:
        source = (
            document.metadata.get("file_name")
            or document.metadata.get("source")
            or "Unknown source"
        )

        page = document.metadata.get("page")
        source_key = (source, page)

        if source_key in seen:
            continue

        seen.add(source_key)

        sources.append({
            "source": source,
            "page": page,
        })

    return sources
