"""End-to-end PDF document ingestion service."""

from hashlib import sha256
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings

from backend.app.rag.document_loader import load_pdf
from backend.app.rag.chunker import split_documents
from backend.app.rag.embeddings import get_embeddings
from backend.app.rag.vector_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_PERSIST_DIRECTORY,
    add_documents_to_store,
    create_vector_store,
)


def _generate_chunk_ids(source_path: str, count: int) -> list[str]:
    """Generate stable IDs for chunks belonging to one PDF."""
    return [
        sha256(f"{source_path}:{index}".encode("utf-8")).hexdigest()
        for index in range(count)
    ]


def ingest_pdf(
    file_path: str | Path,
    *,
    embedding_function: Embeddings | None = None,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> dict[str, Any]:
    """
    Load, chunk, embed and store a PDF.

    Re-ingesting a PDF at the same path updates existing chunk IDs
    and removes obsolete chunks from previous versions.

    Args:
        file_path: Path to the source PDF.
        embedding_function: Optional embedding model. If omitted,
            the configured Hugging Face model is loaded.
        persist_directory: ChromaDB persistence directory.
        collection_name: ChromaDB collection name.
        chunk_size: Maximum character count per chunk.
        chunk_overlap: Character overlap between consecutive chunks.

    Returns:
        Ingestion statistics and the generated document IDs.
    """
    source_path = Path(file_path).expanduser().resolve()
    source_path_string = str(source_path)

    # Stage 1: Extract page-level documents.
    page_documents = load_pdf(source_path)

    if not page_documents:
        raise ValueError(
            f"No extractable text found in PDF: {source_path.name}"
        )

    # Stage 2: Split documents into smaller chunks.
    chunks = split_documents(
        page_documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    if not chunks:
        raise ValueError(
            f"No document chunks were generated for: {source_path.name}"
        )

    # Stage 3: Initialize the embedding model.
    active_embeddings = (
        embedding_function
        if embedding_function is not None
        else get_embeddings()
    )

    # Stage 4: Create or reopen the persistent vector store.
    vector_store = create_vector_store(
        embedding_function=active_embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )

    # Find chunks previously ingested from this exact source path.
    existing_records = vector_store.get(
        where={"source_path": source_path_string}
    )
    previous_ids = set(existing_records.get("ids", []))

    # Stage 5: Store the new chunks using stable IDs.
    chunk_ids = _generate_chunk_ids(source_path_string, len(chunks))

    stored_ids = add_documents_to_store(
        vector_store,
        chunks,
        ids=chunk_ids,
    )

    # Remove obsolete chunks only after the new chunks are stored.
    obsolete_ids = previous_ids - set(stored_ids)

    if obsolete_ids:
        vector_store.delete(ids=sorted(obsolete_ids))

    # Calculate ingestion statistics.
    processed_pages = {
        document.metadata["page"]
        for document in page_documents
        if "page" in document.metadata
    }

    return {
        "source": source_path.name,
        "source_path": source_path_string,
        "pages_processed": len(processed_pages),
        "chunks_created": len(chunks),
        "document_ids": stored_ids,
        "collection_name": collection_name,
        "persist_directory": str(
            Path(persist_directory).expanduser().resolve()
        ),
        "previous_chunks_found": len(previous_ids),
        "obsolete_chunks_removed": len(obsolete_ids),
    }
