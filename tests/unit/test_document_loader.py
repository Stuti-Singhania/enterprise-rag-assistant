"""Unit tests for PDF document loading."""

from unittest.mock import Mock

import pytest

from backend.app.rag import document_loader


def mock_pdf_reader(monkeypatch, pages):
    """Replace PdfReader with a mocked reader."""
    reader = Mock()
    reader.pages = pages

    monkeypatch.setattr(
        document_loader,
        "PdfReader",
        lambda _: reader,
    )


def test_load_pdf_extracts_text_and_preserves_metadata(
    tmp_path, monkeypatch
):
    pdf_path = tmp_path / "employee_handbook.pdf"
    pdf_path.write_bytes(b"Mock PDF content")

    first_page = Mock()
    first_page.extract_text.return_value = " HR policies and guidelines "

    empty_page = Mock()
    empty_page.extract_text.return_value = "   "

    third_page = Mock()
    third_page.extract_text.return_value = "Employee leave policy."

    mock_pdf_reader(
        monkeypatch,
        [first_page, empty_page, third_page],
    )

    documents = document_loader.load_pdf(pdf_path)

    assert len(documents) == 2

    assert documents[0].page_content == "HR policies and guidelines"
    assert documents[0].metadata["source"] == "employee_handbook.pdf"
    assert documents[0].metadata["file_name"] == "employee_handbook.pdf"
    assert documents[0].metadata["page"] == 1
    assert documents[0].metadata["source_path"] == str(pdf_path.resolve())

    assert documents[1].page_content == "Employee leave policy."
    assert documents[1].metadata["page"] == 3


def test_load_pdf_raises_error_for_missing_file(tmp_path):
    missing_pdf = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        document_loader.load_pdf(missing_pdf)


def test_load_pdf_rejects_non_pdf_files(tmp_path):
    text_file = tmp_path / "document.txt"
    text_file.write_text("Some text", encoding="utf-8")

    with pytest.raises(ValueError, match="Expected a PDF file"):
        document_loader.load_pdf(text_file)


def test_load_pdf_returns_empty_list_for_pdf_without_pages(
    tmp_path, monkeypatch
):
    pdf_path = tmp_path / "empty.pdf"
    pdf_path.write_bytes(b"Mock empty PDF")

    mock_pdf_reader(monkeypatch, [])

    documents = document_loader.load_pdf(pdf_path)

    assert documents == []
