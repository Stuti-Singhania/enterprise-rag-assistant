"""Local Hugging Face embeddings for RAGAS evaluation."""

from ragas.embeddings import HuggingFaceEmbeddings

from backend.app.core.config import settings


def get_evaluation_embeddings() -> HuggingFaceEmbeddings:
    """Create the configured local RAGAS embedding adapter."""

    return HuggingFaceEmbeddings(
        model=settings.ragas_embedding_model,
        device=settings.ragas_embedding_device,
        normalize_embeddings=settings.ragas_embedding_normalize,
    )
