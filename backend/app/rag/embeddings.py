"""Hugging Face embedding model configuration for the RAG pipeline."""

from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_DEVICE = "cpu"


def get_embeddings(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    device: str = DEFAULT_DEVICE,
    normalize_embeddings: bool = True,
    cache_folder: str | Path | None = None,
) -> HuggingFaceEmbeddings:
    """
    Create and configure a Hugging Face sentence embedding model.

    Args:
        model_name: Hugging Face model identifier.
        device: Execution device, such as cpu or cuda.
        normalize_embeddings: Whether to normalize generated vectors.
        cache_folder: Optional local directory for model files.

    Returns:
        A configured LangChain HuggingFaceEmbeddings instance.
    """
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name must be a non-empty string.")

    if not isinstance(device, str) or not device.strip():
        raise ValueError("device must be a non-empty string.")

    if not isinstance(normalize_embeddings, bool):
        raise ValueError("normalize_embeddings must be a boolean.")

    resolved_cache_folder = None

    if cache_folder is not None:
        resolved_cache_folder = str(
            Path(cache_folder).expanduser()
        )

    return HuggingFaceEmbeddings(
        model_name=model_name.strip(),
        model_kwargs={"device": device.strip()},
        encode_kwargs={
            "normalize_embeddings": normalize_embeddings,
        },
        query_encode_kwargs={
            "normalize_embeddings": normalize_embeddings,
        },
        cache_folder=resolved_cache_folder,
        show_progress=False,
    )
