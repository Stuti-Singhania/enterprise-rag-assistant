"""Tests for semantic retrieval and source citations."""

import pytest

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from backend.app.rag.vector_store import (
    add_documents_to_store,
    create_vector_store,
)
from backend.app.services.retrieval_service import (
    extract_sources,
    format_retrieved_context,
    retrieve_documents,
)


class KeywordEmbeddings(Embeddings):
    """Deterministic embeddings for retrieval tests."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        text = text.lower()

        # Distinguish employee records from leave policies.
        if "records" in text:
            return [1.0, 0.0, 0.0]

        if "leave" in text:
            return [0.0, 1.0, 0.0]

        if any(word in text for word in ("finance", "budget")):
            return [0.0, 0.0, 1.0]

        return [0.0, 0.0, 0.0]

@pytest.fixture
def retrieval_environment(tmp_path):
    """Create a populated persistent ChromaDB collection."""

    embeddings = KeywordEmbeddings()
    persist_path = tmp_path / "retrieval_chroma"
    collection_name = "retrieval_test"

    store = create_vector_store(
        embedding_function=embeddings,
        persist_directory=persist_path,
        collection_name=collection_name,
    )

    documents = [
        Document(
            page_content="HR manages employee records and staff policies.",
            metadata={
                "source": "employee_handbook.pdf",
                "file_name": "employee_handbook.pdf",
                "page": 2,
                "source_path": "/documents/employee_handbook.pdf",
                "department": "HR",
            },
        ),
        Document(
            page_content="Finance manages company budgets and expenses.",
            metadata={
                "source": "finance_report.pdf",
                "file_name": "finance_report.pdf",
                "page": 5,
                "source_path": "/documents/finance_report.pdf",
                "department": "Finance",
            },
        ),
        Document(
            page_content="HR policies describe employee leave and benefits.",
            metadata={
                "source": "employee_handbook.pdf",
                "file_name": "employee_handbook.pdf",
                "page": 3,
                "source_path": "/documents/employee_handbook.pdf",
                "department": "HR",
            },
        ),
    ]

    add_documents_to_store(store, documents)

    return {
        "embeddings": embeddings,
        "persist_directory": persist_path,
        "collection_name": collection_name,
    }


def test_retrieve_documents_returns_relevant_results(
    retrieval_environment,
):
    results = retrieve_documents(
        query="Who manages employee records?",
        embedding_function=retrieval_environment["embeddings"],
        persist_directory=retrieval_environment["persist_directory"],
        collection_name=retrieval_environment["collection_name"],
        k=1,
    )

    assert len(results) == 1
    assert "employee records" in results[0].page_content
    assert results[0].metadata["department"] == "HR"


def test_retrieve_documents_respects_top_k(retrieval_environment):
    results = retrieve_documents(
        query="employee records",
        embedding_function=retrieval_environment["embeddings"],
        persist_directory=retrieval_environment["persist_directory"],
        collection_name=retrieval_environment["collection_name"],
        k=2,
    )

    assert len(results) == 2


def test_retrieve_documents_supports_metadata_filter(
    retrieval_environment,
):
    results = retrieve_documents(
        query="company policies",
        embedding_function=retrieval_environment["embeddings"],
        persist_directory=retrieval_environment["persist_directory"],
        collection_name=retrieval_environment["collection_name"],
        k=3,
        metadata_filter={"department": "Finance"},
    )

    assert len(results) == 1
    assert results[0].metadata["department"] == "Finance"


def test_retrieved_documents_preserve_source_metadata(
    retrieval_environment,
):
    results = retrieve_documents(
        query="employee records",
        embedding_function=retrieval_environment["embeddings"],
        persist_directory=retrieval_environment["persist_directory"],
        collection_name=retrieval_environment["collection_name"],
        k=1,
    )

    assert results[0].metadata["source"] == "employee_handbook.pdf"
    assert results[0].metadata["page"] == 2


def test_blank_query_is_rejected(retrieval_environment):
    with pytest.raises(ValueError, match="query"):
        retrieve_documents(
            query=" ",
            embedding_function=retrieval_environment["embeddings"],
            persist_directory=retrieval_environment["persist_directory"],
            collection_name=retrieval_environment["collection_name"],
        )


def test_non_positive_k_is_rejected(retrieval_environment):
    with pytest.raises(ValueError, match="positive integer"):
        retrieve_documents(
            query="employee records",
            embedding_function=retrieval_environment["embeddings"],
            persist_directory=retrieval_environment["persist_directory"],
            collection_name=retrieval_environment["collection_name"],
            k=0,
        )


def test_context_contains_source_and_page_information():
    documents = [
        Document(
            page_content="HR manages employee records.",
            metadata={
                "source": "employee_handbook.pdf",
                "page": 2,
            },
        )
    ]

    context = format_retrieved_context(documents)

    assert "Source: employee_handbook.pdf" in context
    assert "Page: 2" in context
    assert "HR manages employee records." in context


def test_context_for_empty_results_is_empty():
    assert format_retrieved_context([]) == ""


def test_extract_sources_removes_duplicate_references():
    documents = [
        Document(
            page_content="First chunk.",
            metadata={"source": "employee_handbook.pdf", "page": 2},
        ),
        Document(
            page_content="Second chunk.",
            metadata={"source": "employee_handbook.pdf", "page": 2},
        ),
        Document(
            page_content="Third chunk.",
            metadata={"source": "employee_handbook.pdf", "page": 3},
        ),
        Document(
            page_content="Fourth chunk.",
            metadata={"source": "finance_report.pdf", "page": 5},
        ),
    ]

    sources = extract_sources(documents)

    assert sources == [
        {"source": "employee_handbook.pdf", "page": 2},
        {"source": "employee_handbook.pdf", "page": 3},
        {"source": "finance_report.pdf", "page": 5},
    ]


def test_context_does_not_expose_absolute_source_path():
    documents = [
        Document(
            page_content="Company policy information.",
            metadata={
                "source": "policy.pdf",
                "page": 1,
                "source_path": "/private/server/documents/policy.pdf",
            },
        )
    ]

    context = format_retrieved_context(documents)

    assert "policy.pdf" in context
    assert "/private/server/documents" not in context
