"""Build an isolated ChromaDB corpus for RAG evaluation."""

from pathlib import Path
from typing import Any

from backend.app.core.config import settings
from backend.app.rag.embeddings import get_embeddings
from backend.app.services.ingestion_service import ingest_pdf
from backend.app.evaluation.dataset import load_dataset_definition


PROJECT_ROOT = Path(__file__).resolve().parents[3]

EVALUATION_PERSIST_DIRECTORY = (
    PROJECT_ROOT / "evals" / "chroma_db"
)

EVALUATION_COLLECTION_NAME = "enterprise_rag_eval_v1"


def build_evaluation_corpus(
    persist_directory: str | Path | None = None,
) -> dict[str, Any]:
    """Ingest synthetic evaluation PDFs into a separate collection."""

    definition = load_dataset_definition()

    directory = Path(
        persist_directory or EVALUATION_PERSIST_DIRECTORY
    ).expanduser().resolve()

    production_directory = (PROJECT_ROOT / "chroma_db").resolve()

    if directory == production_directory:
        raise ValueError(
            "Evaluation corpus cannot use the production ChromaDB directory."
        )

    # Validate all source documents before starting ingestion.
    sources = []

    for document in definition["documents"]:
        filename = document["filename"]

        if Path(filename).name != filename:
            raise ValueError(
                f"Invalid evaluation filename: {filename}"
            )

        source_path = PROJECT_ROOT / "evals" / "fixtures" / filename

        if not source_path.is_file():
            raise FileNotFoundError(
                f"Evaluation source document not found: {source_path}"
            )

        sources.append((document, source_path))

    # Use the same embedding model and normalization as the RAG pipeline.
    embeddings = get_embeddings(
        model_name=settings.ragas_embedding_model,
        device=settings.ragas_embedding_device,
        normalize_embeddings=settings.ragas_embedding_normalize,
    )

    ingestion_results = []

    for document, source_path in sources:
        result = ingest_pdf(
            file_path=source_path,
            department=document["department"],
            embedding_function=embeddings,
            persist_directory=directory,
            collection_name=EVALUATION_COLLECTION_NAME,
        )

        ingestion_results.append({
            "source": result["source"],
            "department": result["department"],
            "pages_processed": result["pages_processed"],
            "chunks_created": result["chunks_created"],
        })

    return {
        "collection_name": EVALUATION_COLLECTION_NAME,
        "persist_directory": str(directory),
        "documents_ingested": len(ingestion_results),
        "total_chunks": sum(
            item["chunks_created"] for item in ingestion_results
        ),
        "documents": ingestion_results,
    }
