
# Enterprise RAG Assistant

A secure enterprise Retrieval-Augmented Generation (RAG) application with Role-Based Access Control (RBAC), guardrails, monitoring, and automated evaluation.

## Core Features

- Document ingestion and semantic retrieval
- Role-Based Access Control (RBAC)
- PII protection and prompt injection detection
- Out-of-scope question detection
- Groq-powered LLM responses
- ChromaDB vector storage
- LangSmith monitoring
- RAGAS evaluation
- Token usage and cost tracking

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| Backend | FastAPI |
| RAG Framework | LangChain |
| Vector Database | ChromaDB |
| LLM | Groq Cloud |
| Frontend | Streamlit |
| Monitoring | LangSmith |
| Evaluation | RAGAS, Pytest |
| Deployment | Docker, Azure |
| Version Control | Git, GitHub |

## Project Architecture

The application follows a modular architecture:

- Backend: API endpoints, business logic, security, and RAG services.
- Frontend: Streamlit-based user interface.
- Data: Raw and processed enterprise documents.
- Tests: Unit and integration tests.
- Evaluations: RAG quality and performance evaluation.

## Development Roadmap

1. Project foundation
2. Document ingestion
3. RAG pipeline
4. Authentication and RBAC
5. Guardrails
6. Frontend
7. Monitoring and evaluation
8. Deployment

## Project Status

Under development.

## Getting Started

Python 3.12 is required.

Create and configure the project environment before installing dependencies.

The detailed setup instructions will be added as development progresses.
