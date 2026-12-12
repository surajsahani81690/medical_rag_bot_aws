# Medibot

Medibot is a conversational medical-reference assistant that uses retrieval-augmented generation (RAG) to answer questions from *The Gale Encyclopedia of Medicine, Second Edition*. The application has a Streamlit frontend and a separate FastAPI backend. Conversation state is persisted in PostgreSQL, reference content is retrieved from Pinecone, and Redis provides exact and semantic response caching.

> **Important:** This project is for educational and informational use only. It is not a medical professional and does not provide diagnosis or personal treatment advice. For medical concerns, consult a qualified healthcare professional. For emergencies, contact local emergency services.

## Features

- Streamlit chat UI with conversation history
- FastAPI backend with streaming chat responses and thread-history endpoints
- LangGraph workflow for conversation-aware question analysis, retrieval, and answer generation
- Pinecone vector search over the reference content
- Groq-hosted `openai/gpt-oss-20b` answer generation
- Google Gemini embeddings (`gemini-embedding-001`, 768 dimensions)
- PostgreSQL-backed LangGraph checkpoints and chat titles
- Redis exact-match and semantic response caching
- Input screening and masking for selected personal information
- Optional LangSmith tracing

## Architecture

```mermaid
flowchart LR
    U[Browser] --> F[Streamlit frontend]
    F -->|HTTP and streamed responses| B[FastAPI backend]
    B --> G[LangGraph workflow]
    G -->|vector retrieval| P[Pinecone]
    G -->|generation and embeddings| M[Groq and Google AI]
    G -->|checkpoints and titles| D[Cloud PostgreSQL]
    G -->|response cache| R[Redis with Search]
```

The frontend and backend are built as separate containers. The backend connects to the managed PostgreSQL database and external services; PostgreSQL is not run by the included Docker Compose configuration.

## Repository layout

```text
.
├── backend/
│   ├── main.py                 # FastAPI app, lifecycle, and health endpoint
│   ├── database.py             # PostgreSQL connection pool and checkpoint setup
│   ├── routes/                 # Chat and conversation-thread endpoints
│   └── schemas/                # API request and response models
├── src/
│   ├── rag_graph.py            # LangGraph workflow
│   ├── pinecone_retriever.py   # Pinecone vector retrieval
│   ├── generator.py            # Context-grounded answer generation
│   ├── embeddings.py           # Google Gemini embedding configuration
│   └── cache.py                # Redis exact and semantic cache
├── frontend2.py                # Streamlit UI
├── Dockerfile.backend
├── Dockerfile.frontend
├── compose.yaml                # Local container orchestration
├── requirements.txt            # Backend dependencies
└── requirements_frontend.txt   # Frontend dependencies
```

## Prerequisites

- Docker and Docker Compose
- A Groq API key
- A Google AI API key
- A Pinecone index populated with the reference chunks
- A cloud PostgreSQL database reachable from the backend
- Redis with the Search module enabled (Redis Stack or a compatible managed Redis service)

The Pinecone index must use 768-dimensional vectors generated with the same embedding model configured by the application. The retriever searches the `gale` namespace.

## Configuration and secrets

The backend loads its environment from `.env` when running locally. Create this file in the repository root and do not commit it:

```env
GROQ_API_KEY=your_groq_api_key
GOOGLE_API_KEY=your_google_ai_api_key
PINECONE=your_pinecone_api_key
PINECONE_INDEX_NAME=your_pinecone_index_name
DB_URI=postgresql://user:password@host:5432/database?sslmode=require
REDIS_URL=rediss://user:password@host:port

# Optional
CACHE_VERSION=v1
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=medibot
LANGCHAIN_TRACING_V2=true
```

Use the exact `PINECONE` variable name above: that is what the current backend reads. URL-encode special characters in connection-string credentials. Use the SSL settings required by your PostgreSQL and Redis providers; many managed services require TLS (`sslmode=require` and/or `rediss://`).

`DB_URI` must point to an existing cloud PostgreSQL database. At startup, the backend creates the chat-title table and initializes the LangGraph checkpoint tables, so the database user needs permission to create tables in the configured schema. Configure the database firewall/security group to accept connections only from the backend's network. Do not expose database credentials to the frontend.

The backend expects `REDIS_URL` to be set. If Redis is unreachable or does not support the Search commands needed for semantic caching, the cache initialization logs a warning and the app can continue without caching.

## Run locally with Docker Compose

1. Configure `.env` with the cloud service credentials above. For Compose, `DB_URI` and `REDIS_URL` must be reachable from inside the backend container; `localhost` in a container refers to that container, not your host computer.
2. Build and start the frontend and backend:

   ```bash
   docker compose up --build -d
   ```

3. Open the Streamlit app at [http://localhost:8501](http://localhost:8501). The backend health endpoint is available at [http://localhost:8000/health](http://localhost:8000/health), and the interactive API docs are at [http://localhost:8000/docs](http://localhost:8000/docs).
4. Stop the containers when finished:

   ```bash
   docker compose down
   ```

The Compose file starts only the application containers; PostgreSQL, Redis, Pinecone, Groq, and Google AI remain external services.

## Run without Docker

Use Python 3.12 for the backend and Python 3.11 or later for the frontend, then install the corresponding requirements:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Start the backend from the repository root:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In another terminal, install the frontend dependencies and run Streamlit:

```bash
pip install -r requirements_frontend.txt
python -m streamlit run frontend2.py
```

The frontend defaults to `http://127.0.0.1:8000`. Set `BACKEND_URL` if the backend is hosted elsewhere.

## AWS deployment and CI/CD

The repository includes Dockerfiles suitable for building the two application images, but it does **not** currently include a GitHub Actions workflow or AWS deployment configuration. Treat the following as a deployment outline, not an already-working automated pipeline.

A typical AWS setup for these containers is:

1. Create an ECR repository for each image and run the services on ECS (for example, Fargate). Put the backend on a private network where possible; expose only the frontend through an HTTPS load balancer or other authenticated ingress. Set the frontend's `BACKEND_URL` to a backend address it can reach within the service network.
2. Keep PostgreSQL and Redis as managed services, and keep Pinecone, Groq, and Google AI credentials outside the images. Ensure the backend network can reach the database and other required providers.
3. Store runtime application secrets in AWS Secrets Manager or Systems Manager Parameter Store and inject them into the backend task at runtime. Do not bake `.env` files or credentials into either image.
4. Configure GitHub Actions to build both Docker images, push them to ECR, and deploy the selected image tags to the AWS services. Prefer GitHub Actions OpenID Connect (OIDC) with a narrowly scoped AWS IAM role instead of long-lived AWS access keys.
5. Add pull-request checks for dependency installation and application/image validation before allowing deployment from the protected deployment branch.

The AWS service, network design, image-tag strategy, GitHub environment, IAM permissions, and workflow triggers need to be selected and configured for your account before deployments can run. After deploying, verify the frontend through its public HTTPS URL and check the backend health endpoint from the service network.

## Data and privacy

- Conversation state and chat titles are stored in the configured PostgreSQL service. Redis cache entries are shared by users and expire after one hour.
- Avoid entering patient-identifying or other sensitive information. Review the retention, access controls, encryption, and provider data-handling settings for PostgreSQL, Redis, Pinecone, Groq, Google AI, and any tracing service before production use.
- LangSmith traces may include prompts, retrieved excerpts, and generated answers. Enable tracing only after reviewing the data-handling implications.
- Input screening and PII masking are basic safeguards, not guarantees.
- Do not redistribute the source encyclopedia PDF or derived vector data publicly; the source material is copyrighted.

## Limitations

- Answers are limited to the content indexed in the Pinecone `gale` namespace. The included reference volume covers entries from *Caffeine* through *Enterovirus infections*; topics outside it may receive an insufficient-information response.
- The reference book may not reflect current medical guidance.
- Retrieval quality depends on the index contents and embedding compatibility.

## Troubleshooting

| Problem | Likely cause and fix |
|---|---|
| Backend fails during startup with a missing environment variable | Check that the backend container received the required `.env` values, including `DB_URI`, `REDIS_URL`, `PINECONE`, `PINECONE_INDEX_NAME`, `GOOGLE_API_KEY`, and `GROQ_API_KEY`. |
| PostgreSQL connection fails | Verify the managed database is running, the URI and TLS options are correct, the database exists, and its network rules allow the backend to connect. |
| PostgreSQL permission error during startup | Grant the database user permission to create and use tables in the schema used for LangGraph checkpoints and chat titles. |
| Frontend reports that the backend is unavailable | Check that the backend container is healthy and that `BACKEND_URL` points to the backend service name and port from the frontend container. |
| Pinecone retrieval fails | Verify the API key, index name, `gale` namespace contents, and 768-dimensional embeddings. |
| Redis cache is disabled or semantic lookup fails | Confirm `REDIS_URL` is reachable from the backend and that the Redis plan supports Search/vector commands. |
| First request is slow | The embedding client and external model services may be initializing or responding to a cold request. |
| `ModuleNotFoundError: No module named 'backend'` or `No module named 'src'` | Run commands from the repository root and use module entry points such as `uvicorn backend.main:app`. |
