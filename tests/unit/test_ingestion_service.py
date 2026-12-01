"""Tests for the end-to-end document ingestion service."""

import pytest

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from backend.app.services import ingestion_service
from backend.app.rag.vector_store import (
    create_vector_store,
    search_documents,
)


class KeywordEmbeddings(Embeddings):
    """Deterministic embeddings for ingestion tests."""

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
def fake_embeddings():
    return KeywordEmbeddings()


@pytest.fixture
def sample_pdf(tmp_path):
    pdf_path = tmp_path / "company_policy.pdf"
    pdf_path.write_bytes(b"Mock PDF file")
    return pdf_path


def make_document(text, page, pdf_path):
    return Document(
        page_content=text,
        metadata={
            "source": pdf_path.name,
            "file_name": pdf_path.name,
            "page": page,
            "source_path": str(pdf_path.resolve()),
        },
    )


def test_ingest_pdf_processes_and_stores_documents(
    sample_pdf,
    tmp_path,
    monkeypatch,
    fake_embeddings,
):
    documents = [
        make_document(
            "HR manages employee records and staff policies.",
            1,
            sample_pdf,
        ),
        make_document(
            "Finance manages company budgets and expenses.",
            2,
            sample_pdf,
        ),
    ]

    monkeypatch.setattr(
        ingestion_service,
        "load_pdf",
        lambda _: documents,
    )

    result = ingestion_service.ingest_pdf(
        sample_pdf,
        embedding_function=fake_embeddings,
        persist_directory=tmp_path / "chroma",
        collection_name="ingestion_test",
    )

    assert result["source"] == "company_policy.pdf"
    assert result["pages_processed"] == 2
    assert result["chunks_created"] == 2
    assert len(result["document_ids"]) == 2
    assert result["previous_chunks_found"] == 0
    assert result["obsolete_chunks_removed"] == 0


def test_ingested_documents_are_searchable(
    sample_pdf,
    tmp_path,
    monkeypatch,
    fake_embeddings,
):
    documents = [
        make_document(
            "The HR department manages employee records.",
            1,
            sample_pdf,
        ),
        make_document(
            "The finance department manages company budgets.",
            2,
            sample_pdf,
        ),
    ]

    monkeypatch.setattr(
        ingestion_service,
        "load_pdf",
        lambda _: documents,
    )

    persist_path = tmp_path / "chroma"

    ingestion_service.ingest_pdf(
        sample_pdf,
        embedding_function=fake_embeddings,
        persist_directory=persist_path,
        collection_name="search_test",
    )

    store = create_vector_store(
        embedding_function=fake_embeddings,
        persist_directory=persist_path,
        collection_name="search_test",
    )

    results = search_documents(
        store,
        query="Who manages employee records?",
        k=1,
    )

    assert len(results) == 1
    assert "employee records" in results[0].page_content
    assert results[0].metadata["source"] == "company_policy.pdf"
    assert results[0].metadata["page"] == 1


def test_empty_pdf_content_is_rejected(
    sample_pdf,
    tmp_path,
    monkeypatch,
    fake_embeddings,
):
    monkeypatch.setattr(
        ingestion_service,
        "load_pdf",
        lambda _: [],
    )

    with pytest.raises(ValueError, match="No extractable text"):
        ingestion_service.ingest_pdf(
            sample_pdf,
            embedding_function=fake_embeddings,
            persist_directory=tmp_path / "chroma",
        )


def test_reingesting_same_pdf_does_not_create_duplicates(
    sample_pdf,
    tmp_path,
    monkeypatch,
    fake_embeddings,
):
    documents = [
        make_document(
            "HR manages employee records.",
            1,
            sample_pdf,
        )
    ]

    monkeypatch.setattr(
        ingestion_service,
        "load_pdf",
        lambda _: documents,
    )

    persist_path = tmp_path / "chroma"

    first_result = ingestion_service.ingest_pdf(
        sample_pdf,
        embedding_function=fake_embeddings,
        persist_directory=persist_path,
        collection_name="idempotency_test",
    )

    second_result = ingestion_service.ingest_pdf(
        sample_pdf,
        embedding_function=fake_embeddings,
        persist_directory=persist_path,
        collection_name="idempotency_test",
    )

    assert first_result["document_ids"] == second_result["document_ids"]
    assert second_result["previous_chunks_found"] == 1

    store = create_vector_store(
        embedding_function=fake_embeddings,
        persist_directory=persist_path,
        collection_name="idempotency_test",
    )

    records = store.get(
        where={"source_path": str(sample_pdf.resolve())}
    )

    assert len(records["ids"]) == 1


def test_reingesting_updated_pdf_removes_obsolete_chunks(
    sample_pdf,
    tmp_path,
    monkeypatch,
    fake_embeddings,
):
    current_documents = [
        make_document(
            "HR employee records and policies. " * 15,
            1,
            sample_pdf,
        )
    ]

    monkeypatch.setattr(
        ingestion_service,
        "load_pdf",
        lambda _: current_documents,
    )

    persist_path = tmp_path / "chroma"

    first_result = ingestion_service.ingest_pdf(
        sample_pdf,
        embedding_function=fake_embeddings,
        persist_directory=persist_path,
        collection_name="update_test",
        chunk_size=30,
        chunk_overlap=0,
    )

    assert first_result["chunks_created"] > 1

    current_documents = [
        make_document(
            "Updated HR policy.",
            1,
            sample_pdf,
        )
    ]

    second_result = ingestion_service.ingest_pdf(
        sample_pdf,
        embedding_function=fake_embeddings,
        persist_directory=persist_path,
        collection_name="update_test",
        chunk_size=30,
        chunk_overlap=0,
    )

    assert second_result["chunks_created"] == 1
    assert second_result["obsolete_chunks_removed"] > 0

    store = create_vector_store(
        embedding_function=fake_embeddings,
        persist_directory=persist_path,
        collection_name="update_test",
    )

    records = store.get(
        where={"source_path": str(sample_pdf.resolve())}
    )

    assert len(records["ids"]) == 1
    assert records["documents"][0] == "Updated HR policy."
