"""End-to-end Retrieval-Augmented Generation service with guardrails."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from backend.app.rag.vector_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_PERSIST_DIRECTORY,
    DEFAULT_SEARCH_K,
)
from backend.app.security.pii import mask_pii
from backend.app.security.prompt_injection import detect_prompt_injection
from backend.app.security.out_of_scope import is_out_of_scope
from backend.app.security.output_validation import validate_generated_output
from backend.app.security.output_validation import OutputValidationError

from backend.app.services.llm_service import (
    FALLBACK_ANSWER,
    UsageCallback,
    generate_answer,
)
from backend.app.services.retrieval_service import (
    extract_sources,
    format_retrieved_context,
    retrieve_documents,
)


ContextCallback = Callable[[list[str]], None]


class PromptInjectionDetected(ValueError):
    """Raised when a user question contains a detected injection attempt."""


class OutOfScopeQuestion(ValueError):
    """Raised when a question is clearly outside enterprise scope."""


def _sanitize_retrieved_documents(
    documents: list[Document],
) -> list[Document]:
    """
    Remove retrieved chunks containing detected prompt injections
    and mask PII in the remaining document content.

    Original document objects are not modified.
    """

    sanitized_documents: list[Document] = []

    for document in documents:
        if detect_prompt_injection(document.page_content):
            continue

        sanitized_documents.append(
            Document(
                page_content=mask_pii(document.page_content),
                metadata=dict(document.metadata),
            )
        )

    return sanitized_documents


def answer_question(
    question: str,
    *,
    embedding_function: Embeddings | None = None,
    llm: BaseChatModel | None = None,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    top_k: int = DEFAULT_SEARCH_K,
    metadata_filter: dict[str, Any] | None = None,
    usage_callback: UsageCallback | None = None,
    context_callback: ContextCallback | None = None,
) -> dict[str, Any]:
    """
    Answer an enterprise question using guarded RAG.

    Workflow:
        1. Validate the question.
        2. Detect prompt injection.
        3. Detect clearly out-of-scope questions.
        4. Mask PII in the question.
        5. Retrieve documents using the supplied trusted filter.
        6. Remove suspicious retrieved chunks and mask document PII.
        7. Generate a grounded LLM answer.
        8. Validate and sanitize the generated answer.
        9. Extract sources from the sanitized retrieved documents.

    An LLM and embedding function can be injected for testing.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")

    normalized_question = question.strip()

    # Stage 1: Detect suspicious user instructions.
    if detect_prompt_injection(normalized_question):
        raise PromptInjectionDetected(
            "The question was rejected by security guardrails."
        )

    # Stage 2: Reject clearly unrelated questions.
    if is_out_of_scope(normalized_question):
        raise OutOfScopeQuestion(
            "The question is outside the scope of the enterprise assistant."
        )

    # Stage 3: Mask PII before retrieval and LLM processing.
    safe_question = mask_pii(normalized_question)

    # Stage 4: Retrieve documents using the existing trusted filter.
    retrieved_documents = retrieve_documents(
        query=safe_question,
        embedding_function=embedding_function,
        persist_directory=persist_directory,
        collection_name=collection_name,
        k=top_k,
        metadata_filter=metadata_filter,
    )

    # Stage 5: Handle empty retrieval.
    if not retrieved_documents:
        if context_callback is not None:
            context_callback([])
        return {
            "question": safe_question,
            "answer": FALLBACK_ANSWER,
            "sources": [],
            "retrieved_chunks": 0,
        }

    # Stage 6: Inspect retrieved content before sending it to the LLM.
    safe_documents = _sanitize_retrieved_documents(
        retrieved_documents
    )

    # If all retrieved chunks are rejected, do not call the LLM.
    if not safe_documents:
        if context_callback is not None:
            context_callback([])
        return {
            "question": safe_question,
            "answer": FALLBACK_ANSWER,
            "sources": [],
            "retrieved_chunks": 0,
        }

    # Stage 7: Construct context using sanitized documents only.
    context = format_retrieved_context(safe_documents)

    if not context.strip():
        if context_callback is not None:
            context_callback([])
        return {
            "question": safe_question,
            "answer": FALLBACK_ANSWER,
            "sources": [],
            "retrieved_chunks": 0,
        }

    # Capture only sanitized chunk text for offline evaluation.
    if context_callback is not None:
        context_callback([
            document.page_content for document in safe_documents
        ])

    # Stage 8: Generate a grounded answer.
    answer = generate_answer(
        question=safe_question,
        context=context,
        llm=llm,
        usage_callback=usage_callback,
    )

    # Stage 9: Validate and sanitize the generated answer.
    safe_answer = validate_generated_output(answer)

    # Stage 10: Extract sources only from accepted documents.
    sources = extract_sources(safe_documents)

    return {
        "question": safe_question,
        "answer": safe_answer,
        "sources": sources,
        "retrieved_chunks": len(safe_documents),
    }
