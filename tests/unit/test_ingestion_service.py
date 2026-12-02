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

        if "records" in text:
            return [1.0, 0.0, 0.0]

        if "leave" in text:
            return [0.0, 1.0, 0.0]

        if any(word in text for word in ("finance", "budget")):
            return [0.0, 0.0, 1.0]

        if any(word in text for word in ("employee", "hr", "staff")):
            return [1.0, 0.0, 0.0]

        return [0.0, 0.0, 0.0]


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
            "HR manages employee benefits and leave policies.",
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
        department="HR",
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
            "The HR department manages employee leave policies.",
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
        department="HR",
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
            department="HR",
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
        department="HR",
        embedding_function=fake_embeddings,
        persist_directory=persist_path,
        collection_name="idempotency_test",
    )

    second_result = ingestion_service.ingest_pdf(
        sample_pdf,
        department="HR",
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
        department="HR",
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
        department="HR",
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


@pytest.mark.parametrize(
    "department, expected_department",
    [
        ("HR", "HR"),
        ("finance", "Finance"),
        ("  marketing  ", "Marketing"),
    ],
)
def test_ingest_pdf_assigns_department_to_every_chunk(
    sample_pdf,
    tmp_path,
    monkeypatch,
    fake_embeddings,
    department,
    expected_department,
):
    documents = [
        make_document(
            f"The {expected_department} department manages company "
            "information, policies and internal operations. " * 10,
            1,
            sample_pdf,
        )
    ]

    monkeypatch.setattr(
        ingestion_service,
        "load_pdf",
        lambda _: documents,
    )

    persist_path = tmp_path / "department_chroma"
    collection_name = f"department_{expected_department.lower()}"

    result = ingestion_service.ingest_pdf(
        sample_pdf,
        department=department,
        embedding_function=fake_embeddings,
        persist_directory=persist_path,
        collection_name=collection_name,
        chunk_size=50,
        chunk_overlap=10,
    )

    store = create_vector_store(
        embedding_function=fake_embeddings,
        persist_directory=persist_path,
        collection_name=collection_name,
    )

    records = store.get(
        where={"source_path": str(sample_pdf.resolve())}
    )

    assert result["department"] == expected_department
    assert result["chunks_created"] > 1
    assert len(records["ids"]) == result["chunks_created"]

    assert all(
        metadata["department"] == expected_department
        for metadata in records["metadatas"]
    )


@pytest.mark.parametrize(
    "department",
    ["Executive", "IT", ""],
)
def test_ingest_pdf_rejects_unsupported_department(
    sample_pdf,
    department,
    monkeypatch,
):
    monkeypatch.setattr(
        ingestion_service,
        "load_pdf",
        lambda _: pytest.fail("PDF loading should not occur."),
    )

    with pytest.raises(ValueError, match="Invalid department"):
        ingestion_service.ingest_pdf(
            sample_pdf,
            department=department,
        )


def test_ingestion_overwrites_existing_department_metadata(
    sample_pdf,
    tmp_path,
    monkeypatch,
    fake_embeddings,
):
    """Department classification is assigned by the ingestion service."""

    document = make_document(
        "HR manages employee records.",
        1,
        sample_pdf,
    )

    # Simulate pre-existing or untrusted document metadata.
    document.metadata["department"] = "Finance"

    monkeypatch.setattr(
        ingestion_service,
        "load_pdf",
        lambda _: [document],
    )

    persist_path = tmp_path / "trusted_department_chroma"

    result = ingestion_service.ingest_pdf(
        sample_pdf,
        department="HR",
        embedding_function=fake_embeddings,
        persist_directory=persist_path,
        collection_name="trusted_department_test",
    )

    store = create_vector_store(
        embedding_function=fake_embeddings,
        persist_directory=persist_path,
        collection_name="trusted_department_test",
    )

    records = store.get(
        where={"source_path": str(sample_pdf.resolve())}
    )

    assert result["department"] == "HR"
    assert len(records["metadatas"]) == 1
    assert records["metadatas"][0]["department"] == "HR"
