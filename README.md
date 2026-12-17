# Enterprise RAG Assistant

A secure enterprise Retrieval-Augmented Generation (RAG) application for asking questions about organizational documents. The application combines document ingestion, semantic retrieval, grounded LLM responses, role-based access control (RBAC), security guardrails, source citations, monitoring, and automated evaluation.

[![CI](https://github.com/Stuti-Singhania/enterprise-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/Stuti-Singhania/enterprise-rag-assistant/actions/workflows/ci.yml)

## Project status

**Phase 8 - containerization and AWS EC2 deployment completed.** The backend and frontend have been deployed with Docker Compose and verified through health checks, application-level tests, and a container-recreation persistence test.

The current EC2 deployment is intentionally private: the frontend is bound to `127.0.0.1:8080` on the instance and is accessed through an SSH tunnel. It is not a public, HTTPS-enabled production endpoint.

## Features

- **Document ingestion:** PDF loading, text extraction, chunking, metadata, and embedding generation.
- **Semantic retrieval:** Hugging Face sentence-transformer embeddings with persistent ChromaDB storage.
- **Grounded answers:** Groq-powered LLM responses based on retrieved organizational documents, with document and page references.
- **RBAC:** Department-aware access for HR, Finance, Marketing, and Executive roles.
- **Authentication:** JWT-based authentication and user management backed by SQLite.
- **Security guardrails:** Prompt-injection detection, PII protection/masking, out-of-scope question detection, and output validation.
- **Monitoring and cost visibility:** LangSmith integration and token-usage/cost tracking configuration.
- **Evaluation and testing:** Pytest unit/integration tests and optional RAGAS evaluation configuration.
- **Containerization:** Separate backend and frontend Docker images, Docker Compose orchestration, health checks, and persistent data mounts.
- **CI:** GitHub Actions checks for the Python test suite, frontend quality, and Docker image builds.

## Technology stack

| Layer | Technology |
|---|---|
| Language | Python 3.12, TypeScript |
| Backend API | FastAPI, Uvicorn |
| RAG orchestration | LangChain |
| LLM provider | Groq Cloud |
| Embeddings | Hugging Face Sentence Transformers |
| Vector store | ChromaDB |
| Relational database | SQLite, SQLAlchemy |
| Authentication | JWT |
| Frontend | React, TypeScript, Vite, Tailwind CSS |
| Web server / reverse proxy | Nginx |
| Monitoring | LangSmith integration |
| Evaluation | RAGAS configuration, Pytest |
| Containers | Docker, Docker Compose |
| CI/CD checks | GitHub Actions |
| Cloud deployment | AWS EC2 (Amazon Linux 2023) |

The deployed backend image uses CPU-only PyTorch. The application was validated on an x86_64 EC2 instance with 2 GiB RAM; monitor memory during embedding and inference workloads before increasing concurrency or workload size.

## Architecture

```mermaid
flowchart TD
    U[User browser] --> N[Nginx frontend container]
    N -->|Static React application| U
    N -->|/api/* reverse proxy| API[FastAPI backend]
    API --> AUTH[Authentication and RBAC]
    AUTH --> GUARD[Security guardrails]
    GUARD --> RAG[RAG service]
    RAG --> EMB[Sentence Transformer embeddings]
    EMB --> CHROMA[(Persistent ChromaDB)]
    RAG --> LLM[Groq LLM]
    RAG --> DB[(SQLite user database)]
    LLM --> RESP[Grounded answer and source references]
    RESP --> N
```

### Request flow

1. The user signs in and receives an authentication token.
2. The FastAPI backend identifies the user's role and applies department-level authorization.
3. Security checks inspect the request before retrieval/generation.
4. The RAG service embeds the query and retrieves authorized document chunks from ChromaDB.
5. The LLM generates an answer grounded in the retrieved context.
6. The API returns the answer with source-document and page references.

## Repository structure

```text
enterprise-rag-assistant/
├── backend/
│   ├── app/
│   │   ├── api/             # Authentication and RAG endpoints
│   │   ├── core/            # Configuration and database setup
│   │   ├── models/          # Database models
│   │   ├── monitoring/      # Usage and monitoring components
│   │   ├── rag/             # Retrieval and RAG components
│   │   ├── security/        # PII, prompt-injection, and output guardrails
│   │   └── services/        # Application services
│   ├── Dockerfile
│   └── requirements-runtime.txt
├── frontend/
│   ├── src/                 # React + TypeScript application
│   ├── Dockerfile
│   └── nginx.conf            # Static hosting and /api reverse proxy
├── data/
│   ├── raw/                 # Source documents (local/private data)
│   └── processed/
├── evals/                   # RAG evaluation assets
├── scripts/                 # Utility scripts
├── tests/
│   ├── unit/
│   └── integration/
├── .github/workflows/ci.yml
├── docker-compose.yml
├── .env.example
├── requirements.txt
└── README.md
```

## Getting started locally

### Prerequisites

- Git
- Docker Engine and Docker Compose
- A Groq API key for LLM-backed question answering

### 1. Clone the repository

```bash
git clone https://github.com/Stuti-Singhania/enterprise-rag-assistant.git
cd enterprise-rag-assistant
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and set at least:

```dotenv
GROQ_API_KEY=your_groq_api_key
SECRET_KEY=generate_a_long_random_secret
```

Keep `.env` private. Do not commit API keys, secret keys, database files, vector-store data, or private source documents. The `.env.example` file documents the supported configuration options, including the Groq model, JWT settings, LangSmith, usage-cost tracking, and RAGAS settings.

### 3. Build and start the application

```bash
docker compose up --build -d
```

The local frontend is available at:

- `http://localhost:8080`

The frontend Nginx server proxies `/api/` requests to the backend service. The backend is not published as a host port in the Compose configuration.

### 4. Check service health

```bash
docker compose ps
curl http://localhost:8080/healthz
curl http://localhost:8080/api/health
```

Expected API health response:

```json
{"status":"healthy","service":"enterprise-rag-assistant"}
```

View logs:

```bash
docker compose logs --tail=100 backend

docker compose logs --tail=100 frontend
```

Stop the containers without deleting persistent volumes:

```bash
docker compose down
```

Do not add `-v` unless you intentionally want to remove named Docker volumes.

## Environment configuration

The tracked `.env.example` is the source of truth for environment variable names and defaults. Important settings include:

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | API credential for Groq-powered generation |
| `GROQ_MODEL` | Groq model used for generation |
| `APP_ENV` | Application environment, such as `development` or `production` |
| `SECRET_KEY` | Secret used by application authentication/security configuration |
| `DATABASE_URL` | SQLAlchemy database connection; defaults to local SQLite |
| `JWT_ALGORITHM` | JWT signing algorithm |
| `JWT_ISSUER` | JWT issuer identifier |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | Access-token lifetime |
| `LANGSMITH_TRACING` / `LANGSMITH_API_KEY` | Optional LangSmith tracing configuration |
| `RAGAS_GENERATION_ENABLED` | Enables optional RAGAS generation/evaluation behavior |

Never put real credentials in source control, screenshots, issue reports, or chat messages.

## Docker images

The repository's root `docker-compose.yml` builds the images from the source tree:

- Backend: `enterprise-rag-backend:phase8-cpu`
- Frontend: `enterprise-rag-frontend:phase8`

The backend Dockerfile installs CPU-only PyTorch and production runtime dependencies, runs the API as a non-root `appuser`, and defines a health check. The frontend is built with Node.js and served by Nginx. Nginx serves the React application and proxies `/api/` to the backend container.

## AWS EC2 deployment (Phase 8)

The Phase 8 deployment was validated on an x86_64 Amazon Linux 2023 EC2 instance using Docker Engine and Docker Compose. The deployment uses the prebuilt images rather than rebuilding the large Python/PyTorch image on the EC2 host.

### Deployment configuration

The EC2 deployment uses a separate Compose file named `docker-compose.ec2.yml` with these properties:

- Uses the prebuilt `enterprise-rag-backend:phase8-cpu` and `enterprise-rag-frontend:phase8` images (`pull_policy: never`).
- Sets `APP_ENV=production` and uses the mounted SQLite database.
- Persists `app.db`, `chroma_db/`, and `data/` through host bind mounts.
- Persists the Hugging Face model cache in the `hf_cache` named volume.
- Exposes the backend only to the internal Compose network.
- Binds Nginx to `127.0.0.1:8080` on the EC2 host.
- Waits for the backend health check before starting the frontend.

The EC2-specific Compose file was created on the instance for the verified deployment and is not included in the repository's tracked root Compose file. Its configuration is:

```yaml
services:
  backend:
    image: enterprise-rag-backend:phase8-cpu
    pull_policy: never
    env_file:
      - .env
    environment:
      APP_ENV: production
      DATABASE_URL: sqlite:///./app.db
    volumes:
      - ./app.db:/app/app.db
      - ./chroma_db:/app/chroma_db
      - ./data:/app/data
      - hf_cache:/home/appuser/.cache/huggingface
    expose:
      - "8000"
    init: true
    restart: unless-stopped
    stop_grace_period: 30s

  frontend:
    image: enterprise-rag-frontend:phase8
    pull_policy: never
    ports:
      - "127.0.0.1:8080:80"
    depends_on:
      backend:
        condition: service_healthy
    restart: unless-stopped

volumes:
  hf_cache:
```

Save this as `docker-compose.ec2.yml` on the EC2 host (or maintain it as a deployment file in your own branch) and validate it before starting services:

```bash
docker compose -f docker-compose.ec2.yml config --quiet
docker compose -f docker-compose.ec2.yml up -d
docker compose -f docker-compose.ec2.yml ps
```

### Private access through an SSH tunnel

The verified deployment does not expose the frontend or backend publicly. Keep the EC2 security group restricted to SSH from your own IP, then create the tunnel from your local machine:

```bash
ssh -i /path/to/your-ec2-key.pem \
  -L 8080:127.0.0.1:8080 \
  ec2-user@YOUR_EC2_PUBLIC_IP
```

Keep the SSH session open and visit `http://localhost:8080` in your browser. Replace the key path and host with your own values; do not publish private key files or instance-specific credentials.

### Persistent data and restart behavior

The deployment keeps the SQLite database, ChromaDB directory, document directory, and Hugging Face cache outside the container writable layer. Container recreation with `docker compose down` followed by `docker compose up -d` was tested; the containers returned to healthy status and an existing HR account could still retrieve the annual-leave answer from the existing handbook vector data.

Back up the database and ChromaDB consistently before upgrades or migrations. Stop the application before making a filesystem-level copy of the SQLite database and ChromaDB directory. Do not use `docker compose down -v` for routine restarts.

## Verification performed

The following checks were completed during Phase 8 deployment validation:

- Backend and frontend Docker containers reached `healthy` status.
- `GET /healthz` returned HTTP 200 through Nginx.
- `GET /api/health` returned HTTP 200 through Nginx.
- HR, Finance, and Marketing demo accounts retrieved their respective policy answers.
- The Executive account retrieved answers across all three departments.
- An HR request for Finance-only information returned an abstention rather than the Finance policy answer.
- A prompt-injection attempt was rejected by the security guardrails.
- An out-of-scope weather question was rejected as outside the enterprise assistant's scope.
- Synthetic email and phone details were not repeated in the tested responses. This verifies observed non-disclosure; it does not independently prove which internal PII-masking branch executed.
- Both containers survived recreation; their restart counts were zero and neither had an OOM kill during the final health inspection.
- The application continued to authenticate an existing user and retrieve the annual-leave answer after container recreation.
- GitHub Actions passed the Python test, frontend quality, and Docker build jobs for the Phase 8 CI changes.

## Known limitations and next improvements

- **Retrieval relevance and citations:** Some multi-document questions returned additional retrieved chunks and source references that did not directly support the answer. Improve retrieval precision, filtering, and citation selection, then add regression tests for irrelevant source references.
- **PII guardrail observability:** Responses did not repeat the synthetic PII used in manual checks. Add focused tests or safe diagnostic instrumentation to prove masking behavior on the exact request/response path.
- **Public production readiness:** The validated EC2 deployment is private and accessed over SSH tunneling. A public deployment still needs a domain, HTTPS/TLS termination, carefully scoped inbound rules, and an operational review before opening access.
- **Small-instance capacity:** The tested EC2 instance has 2 GiB RAM. Load-test embedding and generation, monitor memory/CPU, and tune concurrency before serving multiple users or larger document collections.
- **Operational resilience:** Add scheduled, tested backups and a documented restore procedure for SQLite, ChromaDB, and source documents.

## Security notes

- Never commit `.env`, API keys, JWT secrets, private keys, database files, ChromaDB contents, or private enterprise documents.
- Use synthetic documents and test identities for demos and screenshots.
- Keep the backend on a private container network; do not publish port `8000` directly.
- Do not bind the frontend to `0.0.0.0` for the private EC2 setup shown above.
- Restrict SSH access to trusted IP addresses. Docker-group membership grants powerful, effectively root-equivalent control of the host.
- The current EC2 deployment is a private validation deployment, not a substitute for a complete security audit or a public HTTPS production configuration.

## License

Add a license file before distributing or reusing this project. Until a license is included in the repository, all rights remain with the copyright holder.
