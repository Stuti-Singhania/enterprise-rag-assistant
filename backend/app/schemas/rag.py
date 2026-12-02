"""Request and response schemas for RAG question answering."""

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RAGQueryRequest(BaseModel):
    """Request containing a user's question."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=4000)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        """Reject blank questions and normalize whitespace."""

        normalized = value.strip()

        if not normalized:
            raise ValueError("Question cannot be empty.")

        return normalized


class SourceReference(BaseModel):
    """Document source reference."""

    source: str
    page: int | None = None


class RAGQueryResponse(BaseModel):
    """Response returned by the RAG question-answering API."""

    question: str
    answer: str
    sources: list[SourceReference]
    retrieved_chunks: int
