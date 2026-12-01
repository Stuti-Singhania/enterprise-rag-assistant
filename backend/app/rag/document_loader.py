"""Utilities for loading PDF documents into LangChain Document objects."""

from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader


def load_pdf(file_path: str | Path) -> list[Document]:
    """
    Load a PDF and return one LangChain Document per non-empty page.

    Each document preserves:
    - source: Original PDF filename
    - file_name: Original PDF filename
    - page: One-based PDF page number
    - source_path: Absolute path to the PDF
    """
    pdf_path = Path(file_path).expanduser()

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file, received: {pdf_path}")

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if not pdf_path.is_file():
        raise IsADirectoryError(f"Expected a PDF file, received a directory: {pdf_path}")

    resolved_path = pdf_path.resolve()
    reader = PdfReader(str(resolved_path))

    documents: list[Document] = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        page_text = page_text.strip()

        # Ignore pages without extractable text.
        if not page_text:
            continue

        documents.append(
            Document(
                page_content=page_text,
                metadata={
                    "source": pdf_path.name,
                    "file_name": pdf_path.name,
                    "page": page_number,
                    "source_path": str(resolved_path),
                },
            )
        )

    return documents
