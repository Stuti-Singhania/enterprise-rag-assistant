"""Unit tests for document chunking."""

import pytest
from langchain_core.documents import Document

from backend.app.rag.chunker import split_documents


def test_short_document_remains_one_chunk():
    document = Document(
        page_content="The company leave policy provides 20 days of annual leave.",
        metadata={
            "source": "hr_policy.pdf",
            "page": 2,
        },
    )

    chunks = split_documents(
        [document],
        chunk_size=1000,
        chunk_overlap=200,
    )

    assert len(chunks) == 1
    assert chunks[0].page_content == document.page_content

    assert chunks[0].metadata["source"] == "hr_policy.pdf"
    assert chunks[0].metadata["page"] == 2
    assert chunks[0].metadata["start_index"] == 0


def test_long_document_is_split_into_smaller_chunks():
    document = Document(
        page_content="ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        metadata={"source": "finance.pdf", "page": 1},
    )

    chunks = split_documents(
        [document],
        chunk_size=10,
        chunk_overlap=3,
    )

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 10 for chunk in chunks)


def test_chunk_overlap_is_preserved():
    document = Document(
        page_content="ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        metadata={"source": "finance.pdf", "page": 1},
    )

    chunks = split_documents(
        [document],
        chunk_size=10,
        chunk_overlap=3,
    )

    assert chunks[0].page_content[-3:] == chunks[1].page_content[:3]


def test_metadata_is_preserved_across_chunks():
    document = Document(
        page_content="ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        metadata={
            "source": "employee_handbook.pdf",
            "file_name": "employee_handbook.pdf",
            "page": 5,
            "source_path": "/data/raw/employee_handbook.pdf",
        },
    )

    chunks = split_documents(
        [document],
        chunk_size=10,
        chunk_overlap=3,
    )

    for chunk in chunks:
        assert chunk.metadata["source"] == "employee_handbook.pdf"
        assert chunk.metadata["page"] == 5
        assert chunk.metadata["file_name"] == "employee_handbook.pdf"
        assert chunk.metadata["source_path"] == (
            "/data/raw/employee_handbook.pdf"
        )

    assert chunks[0].metadata["start_index"] == 0


def test_multiple_documents_keep_separate_page_metadata():
    documents = [
        Document(
            page_content="First page content.",
            metadata={"source": "policy.pdf", "page": 1},
        ),
        Document(
            page_content="Second page content.",
            metadata={"source": "policy.pdf", "page": 2},
        ),
    ]

    chunks = split_documents(documents)

    assert len(chunks) == 2
    assert chunks[0].metadata["page"] == 1
    assert chunks[1].metadata["page"] == 2


def test_empty_document_list_returns_empty_list():
    assert split_documents([]) == []


def test_zero_chunk_size_is_rejected():
    document = Document(page_content="Test document")

    with pytest.raises(ValueError, match="chunk_size"):
        split_documents([document], chunk_size=0)


def test_negative_overlap_is_rejected():
    document = Document(page_content="Test document")

    with pytest.raises(ValueError, match="chunk_overlap"):
        split_documents(
            [document],
            chunk_size=100,
            chunk_overlap=-1,
        )


def test_overlap_equal_to_chunk_size_is_rejected():
    document = Document(page_content="Test document")

    with pytest.raises(ValueError, match="smaller than chunk_size"):
        split_documents(
            [document],
            chunk_size=100,
            chunk_overlap=100,
        )
