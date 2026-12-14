"""Generate evaluation answers using the existing guarded RAG pipeline."""

from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from backend.app.core.config import settings
from backend.app.evaluation.corpus import (
    EVALUATION_COLLECTION_NAME,
    EVALUATION_PERSIST_DIRECTORY,
)
from backend.app.evaluation.dataset import load_dataset_definition
from backend.app.rag.embeddings import get_embeddings
from backend.app.models.user import UserRole
from backend.app.security.authorization import build_department_filter
from backend.app.services.llm_service import get_llm
from backend.app.services.rag_service import answer_question


def run_generation(
    *,
    llm: BaseChatModel | None = None,
    dataset_path: str | Path | None = None,
    max_cases: int | None = None,
) -> dict[str, Any]:
    """Generate answers and capture sanitized retrieval contexts.

    Live generation is disabled by default. Set
    RAGAS_GENERATION_ENABLED=true explicitly to enable it.
    """

    if not settings.ragas_generation_enabled:
        raise RuntimeError(
            "RAGAS generation is disabled. Set "
            "RAGAS_GENERATION_ENABLED=true to enable answer generation."
        )

    if (
        max_cases is not None
        and (
            not isinstance(max_cases, int)
            or isinstance(max_cases, bool)
            or max_cases <= 0
        )
    ):
        raise ValueError("max_cases must be a positive integer.")

    definition = load_dataset_definition(dataset_path)
    cases = definition["cases"]

    if max_cases is not None:
        cases = cases[:max_cases]

    # Reuse the same local embedding model as document ingestion.
    embeddings = get_embeddings(
        model_name=settings.ragas_embedding_model,
        device=settings.ragas_embedding_device,
        normalize_embeddings=settings.ragas_embedding_normalize,
    )

    active_llm = llm if llm is not None else get_llm()

    model_name = (
        getattr(active_llm, "model_name", None)
        or getattr(active_llm, "model", None)
        or "injected-test-model"
    )

    generated_cases = []

    for case in cases:
        captured_contexts: list[list[str]] = []

        result = answer_question(
            question=case["user_input"],
            embedding_function=embeddings,
            llm=active_llm,
            persist_directory=EVALUATION_PERSIST_DIRECTORY,
            collection_name=EVALUATION_COLLECTION_NAME,
            metadata_filter=build_department_filter(
                UserRole(case["role"])
            ),
            context_callback=captured_contexts.append,
        )

        retrieved_contexts = (
            captured_contexts[-1] if captured_contexts else []
        )

        generated_cases.append({
            "id": case["id"],
            "role": case["role"],
            "user_input": case["user_input"],
            "response": result["answer"],
            "reference": case["reference"],
            "reference_contexts": case["reference_contexts"],
            "retrieved_contexts": retrieved_contexts,
            "expected_source": case["expected_source"],
            "sources": result["sources"],
            "retrieved_chunks": result["retrieved_chunks"],
        })

    return {
        "dataset_name": definition["dataset_name"],
        "generation_model": str(model_name),
        "generated_cases": len(generated_cases),
        "cases": generated_cases,
    }
