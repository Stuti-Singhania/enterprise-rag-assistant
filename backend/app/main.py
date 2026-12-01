from fastapi import FastAPI

app = FastAPI(
    title="Enterprise RAG Assistant",
    description="A secure enterprise RAG application with RBAC and guardrails.",
    version="0.1.0",
)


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
