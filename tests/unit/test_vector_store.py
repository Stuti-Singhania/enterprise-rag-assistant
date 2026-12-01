"""Unit and integration tests for ChromaDB vector storage."""

import pytest

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from backend.app.rag.vector_store import (
    add_documents_to_store,
    create_vector_store,
    search_documents,
)


class KeywordEmbeddings(Embeddings):
    """Deterministic embeddings for local vector-store tests."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        text = text.lower()

        if any(word in text for word in ("employee", "hr", "staff")):
            return [1.0, 0.0, 0.0]

        if any(word in text for word in ("finance", "budget")):
            return [0.0, 1.0, 0.0]

        return [0.0, 0.0, 1.0]


@pytest.fixture
def test_embeddings():
    return KeywordEmbeddings()


@pytest.fixture
def vector_store(tmp_path, test_embeddings):
    return create_vector_store(
        embedding_function=test_embeddings,
        persist_directory=tmp_path / "chroma_test",
        collection_name="test_documents",
    )


def test_create_vector_store_creates_persistent_directory(
    tmp_path, test_embeddings
):
    persist_path = tmp_path / "chroma_test"

    store = create_vector_store(
        embedding_function=test_embeddings,
        persist_directory=persist_path,
    )

    assert persist_path.exists()
    assert persist_path.is_dir()
    assert store is not None


def test_empty_collection_name_is_rejected(test_embeddings, tmp_path):
    with pytest.raises(ValueError, match="collection_name"):
        create_vector_store(
            embedding_function=test_embeddings,
            persist_directory=tmp_path / "chroma_test",
            collection_name=" ",
        )


def test_add_documents_returns_supplied_ids(vector_store):
    documents = [
        Document(
            page_content="HR manages employee records.",
            metadata={"department": "HR", "page": 1},
        ),
        Document(
            page_content="Finance manages company budgets.",
            metadata={"department": "Finance", "page": 2},
        ),
    ]

    ids = add_documents_to_store(
        vector_store,
        documents,
        ids=["hr-001", "finance-001"],
    )

    assert ids == ["hr-001", "finance-001"]


def test_add_documents_generates_ids_when_not_provided(vector_store):
    documents = [
        Document(page_content="Employee records and HR policies.")
    ]

    ids = add_documents_to_store(vector_store, documents)

    assert len(ids) == 1
    assert isinstance(ids[0], str)


def test_empty_document_list_returns_empty_list(vector_store):
    assert add_documents_to_store(vector_store, []) == []


def test_document_id_count_must_match_document_count(vector_store):
    documents = [
        Document(page_content="HR employee records."),
        Document(page_content="Finance budget records."),
    ]

    with pytest.raises(ValueError, match="must match"):
        add_documents_to_store(
            vector_store,
            documents,
            ids=["only-one-id"],
        )


def test_duplicate_document_ids_are_rejected(vector_store):
    documents = [
        Document(page_content="First document."),
        Document(page_content="Second document."),
    ]

    with pytest.raises(ValueError, match="unique"):
        add_documents_to_store(
            vector_store,
            documents,
            ids=["duplicate-id", "duplicate-id"],
        )


def test_similarity_search_returns_relevant_document(vector_store):
    documents = [
        Document(
            page_content="HR manages employee records.",
            metadata={"department": "HR", "page": 1},
        ),
        Document(
            page_content="Finance manages company budgets.",
            metadata={"department": "Finance", "page": 2},
        ),
    ]

    add_documents_to_store(vector_store, documents)

    results = search_documents(
        vector_store,
        query="Who manages employee records?",
        k=1,
    )

    assert len(results) == 1
    assert "employee" in results[0].page_content.lower()
    assert results[0].metadata["department"] == "HR"
    assert results[0].metadata["page"] == 1


def test_similarity_search_supports_metadata_filter(vector_store):
    documents = [
        Document(
            page_content="HR manages employee records.",
            metadata={"department": "HR"},
        ),
        Document(
            page_content="Finance manages company budgets.",
            metadata={"department": "Finance"},
        ),
    ]

    add_documents_to_store(vector_store, documents)

    results = search_documents(
        vector_store,
        query="company policies",
        k=2,
        metadata_filter={"department": "Finance"},
    )

    assert len(results) == 1
    assert results[0].metadata["department"] == "Finance"


def test_persistent_store_can_be_reopened(tmp_path, test_embeddings):
    persist_path = tmp_path / "persistent_chroma"

    first_store = create_vector_store(
        embedding_function=test_embeddings,
        persist_directory=persist_path,
        collection_name="persistence_test",
    )

    document = Document(
        page_content="HR manages employee records.",
        metadata={"source": "employee_handbook.pdf", "page": 3},
    )

    add_documents_to_store(
        first_store,
        [document],
        ids=["persistent-001"],
    )

    # Reopen the same collection from the same directory.
    reopened_store = create_vector_store(
        embedding_function=test_embeddings,
        persist_directory=persist_path,
        collection_name="persistence_test",
    )

    results = search_documents(
        reopened_store,
        query="employee records",
        k=1,
    )

    assert len(results) == 1
    assert results[0].metadata["source"] == "employee_handbook.pdf"
    assert results[0].metadata["page"] == 3


def test_blank_search_query_is_rejected(vector_store):
    with pytest.raises(ValueError, match="query"):
        search_documents(vector_store, query=" ")


def test_non_positive_search_count_is_rejected(vector_store):
    with pytest.raises(ValueError, match="positive integer"):
        search_documents(vector_store, query="employee records", k=0)


def test_non_dictionary_metadata_filter_is_rejected(vector_store):
    with pytest.raises(ValueError, match="metadata_filter"):
        search_documents(
            vector_store,
            query="employee records",
            metadata_filter="HR",
        )
