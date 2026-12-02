"""Authenticated, role-filtered RAG question-answering API."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.models.user import User
from backend.app.schemas.rag import (
    RAGQueryRequest,
    RAGQueryResponse,
)
from backend.app.security.authentication import get_current_user
from backend.app.security.authorization import build_department_filter
from backend.app.services.rag_service import (
    answer_question,
    PromptInjectionDetected,
    OutOfScopeQuestion,
)
from backend.app.services.llm_service import LLMConfigurationError
from backend.app.security.output_validation import OutputValidationError


router = APIRouter(
    prefix="/rag",
    tags=["RAG"],
)


@router.post(
    "/query",
    response_model=RAGQueryResponse,
)
def query_rag(
    request: RAGQueryRequest,
    current_user: Annotated[User, Depends(get_current_user)],
) -> RAGQueryResponse:
    """
    Answer a question using only documents authorized for the user.

    Department permissions are always derived from the authenticated
    user's current database role. Client-supplied filters are not accepted.
    """

    trusted_filter = build_department_filter(current_user.role)

    try:
        result = answer_question(
            question=request.question,
            metadata_filter=trusted_filter,
        )
    except PromptInjectionDetected:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The question was rejected by security guardrails.",
        ) from None
    except OutOfScopeQuestion:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="The question is outside the scope of the enterprise assistant.",
        ) from None
    except OutputValidationError:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="RAG response validation failed.",
        ) from None
    except LLMConfigurationError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG service is not configured.",
        ) from None
    except RuntimeError:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="RAG answer generation failed.",
        ) from None

    return RAGQueryResponse.model_validate(result)
