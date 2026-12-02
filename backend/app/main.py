"""FastAPI application entry point."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.app.api.auth import router as auth_router
from backend.app.api.rag import router as rag_router
from backend.app.core.database import initialize_database


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Initialize database tables when the application starts."""

    initialize_database()
    yield


app = FastAPI(
    title="Enterprise RAG Assistant",
    description="A secure enterprise RAG application with RBAC and guardrails.",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(auth_router)
app.include_router(rag_router)


@app.get("/", tags=["General"])
async def root():
    return {
        "message": "Welcome to Enterprise RAG Assistant",
        "status": "running",
    }


@app.get("/health", tags=["Health"])
async def health_check():
    return {
        "status": "healthy",
        "service": "enterprise-rag-assistant",
    }
