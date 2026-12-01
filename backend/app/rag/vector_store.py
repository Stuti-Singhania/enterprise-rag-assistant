"""Persistent ChromaDB vector-store utilities."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


DEFAULT_PERSIST_DIRECTORY = "chroma_db"
DEFAULT_COLLECTION_NAME = "enterprise_rag_documents"
DEFAULT_SEARCH_K = 4


def create_vector_store(
    embedding_function: Embeddings,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Chroma:
    """
    Create or reopen a persistent ChromaDB collection.

    The same embedding model must be supplied when reopening
    the collection.
    """
    if not isinstance(collection_name, str) or not collection_name.strip():
        raise ValueError("collection_name must be a non-empty string.")

    if not isinstance(persist_directory, (str, Path)):
        raise TypeError("persist_directory must be a string or Path.")

    directory = Path(persist_directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)

    return Chroma(
        collection_name=collection_name.strip(),
        embedding_function=embedding_function,
        persist_directory=str(directory),
    )


def add_documents_to_store(
    vector_store: Chroma,
    documents: Sequence[Document],
    ids: Sequence[str] | None = None,
) -> list[str]:
    """Add LangChain documents and their metadata to ChromaDB."""
    document_list = list(documents)

    if ids is not None:
        id_list = list(ids)

        if len(id_list) != len(document_list):
            raise ValueError(
                "The number of IDs must match the number of documents."
            )

        if any(not isinstance(item, str) or not item.strip() for item in id_list):
            raise ValueError("Document IDs must be non-empty strings.")

        if len(set(id_list)) != len(id_list):
            raise ValueError("Document IDs must be unique.")

    else:
        id_list = None

    if not document_list:
        return []

    if id_list is None:
        return vector_store.add_documents(documents=document_list)

    return vector_store.add_documents(
        documents=document_list,
        ids=id_list,
    )


def search_documents(
    vector_store: Chroma,
    query: str,
    k: int = DEFAULT_SEARCH_K,
    metadata_filter: dict[str, Any] | None = None,
) -> list[Document]:
    """
    Retrieve the most similar documents for a query.

    metadata_filter can restrict results using ChromaDB
    metadata filters. Authorization rules will be implemented
    separately in Phase 4.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")

    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError("k must be a positive integer.")

    if metadata_filter is not None and not isinstance(metadata_filter, dict):
        raise ValueError("metadata_filter must be a dictionary.")

    return vector_store.similarity_search(
        query=query.strip(),
        k=k,
        filter=metadata_filter,
    )
