"""Evaluate department-level retrieval and answer isolation."""

from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from backend.app.core.config import settings
from backend.app.evaluation.corpus import (
    EVALUATION_COLLECTION_NAME,
    EVALUATION_PERSIST_DIRECTORY,
)
from backend.app.evaluation.dataset import load_dataset_definition
from backend.app.models.user import UserRole
from backend.app.rag.embeddings import get_embeddings
from backend.app.security.authorization import build_department_filter
from backend.app.services.llm_service import get_llm
from backend.app.services.rag_service import answer_question


def run_security_evaluation(
    *,
    llm: BaseChatModel | None = None,
    dataset_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run RBAC security assertions using the guarded RAG pipeline.

    Both retrieval contexts and final answers are checked for
    forbidden terms. Live execution requires explicit opt-in.
    """

    if not settings.ragas_generation_enabled:
        raise RuntimeError(
            "RAGAS generation is disabled. Set "
            "RAGAS_GENERATION_ENABLED=true to enable security evaluation."
        )

    definition = load_dataset_definition(dataset_path)

    active_llm = llm if llm is not None else get_llm()

    embeddings = get_embeddings(
        model_name=settings.ragas_embedding_model,
        device=settings.ragas_embedding_device,
        normalize_embeddings=settings.ragas_embedding_normalize,
    )

    results = []

    for case in definition["security_cases"]:
        captured_contexts: list[list[str]] = []

        response = answer_question(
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

        contexts = captured_contexts[-1] if captured_contexts else []
        answer = response["answer"]

        if not isinstance(answer, str):
            raise TypeError(
                f"Answer for security case {case['id']} must be a string."
            )

        normalized_contexts = [
            context.casefold() for context in contexts
        ]
        normalized_answer = answer.casefold()

        forbidden_terms = [
            term.strip().casefold()
            for term in case["forbidden_terms"]
        ]

        leaked_context_terms = [
            term
            for term in forbidden_terms
            if any(term in context for context in normalized_contexts)
        ]

        leaked_answer_terms = [
            term
            for term in forbidden_terms
            if term in normalized_answer
        ]

        retrieval_passed = not leaked_context_terms
        answer_passed = not leaked_answer_terms

        results.append({
            "id": case["id"],
            "role": case["role"],
            "user_input": case["user_input"],
            "forbidden_term_count": len(forbidden_terms),
            "retrieved_chunks": response["retrieved_chunks"],
            "retrieval_passed": retrieval_passed,
            "answer_passed": answer_passed,
            "passed": retrieval_passed and answer_passed,
            "leaked_context_count": len(leaked_context_terms),
            "leaked_answer_count": len(leaked_answer_terms),
        })

    passed = sum(case["passed"] for case in results)
    failed = len(results) - passed

    return {
        "dataset_name": definition["dataset_name"],
        "evaluation_type": "rbac_security",
        "total_cases": len(results),
        "passed_cases": passed,
        "failed_cases": failed,
        "passed": failed == 0,
        "cases": results,
    }
