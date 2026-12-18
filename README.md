# Atlas — Production RAG Service

A multi-tenant retrieval-augmented generation service with grounded answers, verifiable citations, hybrid PostgreSQL retrieval, safe semantic caching, evaluation, role-based access and observability. The entire stack runs in Docker on one machine; it supports a deterministic offline baseline and native Gemini generation and embeddings.

## Architecture

```mermaid
flowchart LR
    U[Workspace dashboard] --> API[FastAPI / JWT / RBAC]
    API --> R[(Redis rate limits)]
    API --> I[Ingestion and chunking]
    I --> E[Embedding provider]
    I --> P[(Postgres + pgvector)]
    API --> Q[Query pipeline]
    Q --> C[Exact and semantic cache]
    C --> P
    Q --> H[Full-text and vector retrieval]
    H --> P
    H --> RR[Rank fusion and reranking]
    RR --> G[Gemini or extractive baseline]
    G --> V[Citation validation]
    V --> API
    API --> P
    API --> M[Prometheus]
    M --> F[Grafana]
```

## Start the local deployment

Requirements: Docker Desktop with Linux containers, Docker Compose, and a working WSL backend on Windows.

```powershell
Copy-Item .env.example .env
```

Set `POSTGRES_PASSWORD`, `JWT_SECRET`, `BOOTSTRAP_TOKEN` and `GRAFANA_PASSWORD` to unique random secrets. Use a URL-safe PostgreSQL password, a JWT secret of at least 32 characters and a registration token of at least 24. For a credential-free demo, keep `MODEL_MODE=offline`. For the live model, set `MODEL_MODE=gemini` and a valid `GEMINI_API_KEY` in `.env`. Choose a provider configuration appropriate for the documents you submit. Mode, embedding model and generation model are configurable.

```powershell
docker compose up --build -d --wait
docker compose ps --all
```

| Interface | Local address |
|---|---|
| Application dashboard | [http://127.0.0.1:8003/](http://127.0.0.1:8003/) |
| OpenAPI documentation | [http://127.0.0.1:8003/docs](http://127.0.0.1:8003/docs) |
| API health | [http://127.0.0.1:8003/health](http://127.0.0.1:8003/health) |
| Grafana | [http://127.0.0.1:3003/](http://127.0.0.1:3003/) |
| Prometheus | [http://127.0.0.1:9093/](http://127.0.0.1:9093/) |

Create a workspace on the dashboard with your email, a password of at least 12 characters, a workspace name and `BOOTSTRAP_TOKEN` from your local `.env`. The first user is an administrator. Import a text/Markdown document or paste text into the Document library, choose a chunking version, and ask a question about its contents. Every published citation contains the source title and exact excerpt with character offsets. Run the Evaluation lab to compare two configurations on an isolated synthetic benchmark. Sign in to Grafana as `admin` using the configured `GRAFANA_PASSWORD`; the **Production RAG Service** dashboard and Prometheus datasource are provisioned automatically.

Use `docker compose down` to stop while preserving data. The project name and host ports are separate from Project 1. Recreate the API after changing the model configuration using `docker compose up -d --force-recreate api`. To reindex an existing document with a different model or chunking strategy, submit the same content with the desired configuration. Corpus revision changes invalidate cached answers automatically.

## Implementation

- Storage: PostgreSQL 16, pgvector 768-dimensional vectors, SQLAlchemy connections and an Alembic migration. GIN full-text index, tenant index, and HNSW vector index. Current exact semantic ranking uses a materialized tenant-scoped candidate set to avoid approximate filtering loss.
- Retrieval: overlapping character chunks with boundary-aware splitting; PostgreSQL text search (English stemming and cover-density scoring); cosine distance; reciprocal rank fusion; lightweight query-term coverage reranking; top five context chunks. The lexical stage uses PostgreSQL text search instead of a dedicated BM25 engine.
- AI: native Gemini `batchEmbedContents` at 768 dimensions and `generateContent` with a JSON claims contract. Transient provider failures use up to three attempts and bounded backoff, respecting short `Retry-After` delays. Offline mode uses deterministic hashed word features and extractive text, enabling repeatable local/CI tests without a model key.
- Citation validation verifies chunk IDs and exact quoted substrings before publishing claims. Empty accepted claims produce an explicit abstention. Quote validation is necessary evidence checking; entailment beyond the quoted text is measured only by a labeled-answer proxy in the benchmark.
- Cache: PostgreSQL stores answer, citations, query vector, tenant, corpus revision and pipeline identity. Exact matches bypass embeddings and generation. Semantic matches require at least 0.97 cosine similarity and conservative lexical/number/negation guards, and bypass generation. Document changes remove cache entries transactionally; abstentions are uncached.
- Security: scrypt password derivation with per-user random salt, signed JWTs with issuer/audience and two-hour expiration, database-backed membership checks, admin/reader roles, parameterized SQL, composite tenant/document foreign key, scoped queries, local-only registration token, body limits and Redis atomic rate limiting. Source text is untrusted input for Gemini. Local infrastructure is bound to loopback or the internal Compose network.
- Observability: JSON HTTP request logs without document or credential contents, tenant-scoped query metrics and history, Prometheus counters/histograms, provisioned Grafana dashboard for query/HTTP p95, request rate, 5xx error rate, cache and token usage.

## API

| Method and path | Authorization and behavior |
|---|---|
| `POST /api/auth/register` | Registration token; create a workspace and admin. |
| `POST /api/auth/login` | Credentials; issue JWT. |
| `GET /api/me` | Authenticated; current workspace/role. |
| `POST /api/members` | Admin; add a reader or admin. |
| `GET /api/documents` | Authenticated; list own tenant's documents. |
| `POST /api/documents` | Admin; ingest or reindex text with selected chunk version. |
| `DELETE /api/documents/{id}` | Admin; delete own tenant's document and invalidate cache. |
| `POST /api/query` | Authenticated; ask a question, get citations, latency, cache and token/cost data. |
| `GET /api/stats` | Authenticated; tenant-scoped usage/history. |
| `POST /api/evaluations` | Admin; run and persist isolated offline or Gemini benchmark. |
| `GET /api/evaluations` | Admin; list prior workspace evaluations. |
| `GET /health`, `GET /metrics` | Local service readiness and Prometheus metrics. |

Use `Authorization: Bearer <access_token>` for authenticated routes. The generated OpenAPI page provides request schemas.

## Test and evaluate

```powershell
docker compose run --rm -e RUN_INTEGRATION=1 -v "${PWD}/tests:/srv/rag/tests:ro" api python -m unittest discover -s tests -v
docker compose exec -T api python -m app.smoke
docker compose exec -T api python -m app.evaluate
docker compose exec -T api python -m app.evaluate --use-model
```

The last command requires the Gemini configuration and provider quota. All ten automated tests passed on the local Docker deployment. The unit suite includes token/password validation, embeddings, chunking, exact citation verification, semantic-cache guards, the mocked native Gemini contract and bounded transient-error retry behavior. The integration suite covers authentication, authorization, cross-tenant isolation, duplicate upload, evidence-backed answers, exact and semantic caching, deletion invalidation, evaluation isolation, metrics and HTTP 429 rate limits. The HTTP smoke test exercises the deployed service and cleans up its isolated synthetic workspace. CI runs offline tests and the Compose integration suite on a Linux runner. Free-tier configured prices default to zero and provider-reported embedding tokens may be unavailable.

## Evaluation metrics

The benchmark uses four synthetic documents with distractor passages, four labeled answerable questions and an unanswerable question. It compares compact 700-character chunks with the baseline prompt against expanded 1,400-character chunks with the strict evidence prompt. Both variants use the same labels and disable caching. It reports `recall@5`, citation accuracy, labeled answer-and-support correctness as a faithfulness proxy, p50/p95 latency, model token usage and cost. The configurations change two variables at once, so comparative results describe each combined pipeline. The small synthetic sample is a repeatable development benchmark, with limited evidence of generalization.

The offline [evaluation report](evaluation-offline.json) measured 100% recall@5, 100% citation accuracy and 100% faithfulness-proxy score for each variant, with p95 of 28 ms and 26 ms respectively. The deployed [HTTP smoke report](smoke-offline.json) demonstrates a cited answer in 27 ms and its exact cached repeat in 7 ms. These values describe the deterministic offline run and the local machine.

The live [Gemini evaluation report](evaluation-gemini.json) completed five cases per configuration. Both variants achieved 100% recall@5, citation accuracy and labeled faithfulness-proxy score on this synthetic sample. Compact / baseline measured 1,822 ms p95 with 6,340 input tokens, while expanded / strict measured 2,659 ms p95 with 8,354 input tokens. Both correctly abstained from the unsupported question. The [live HTTP smoke report](smoke-gemini.json) verifies real Gemini generation, exact citation and cache reuse (1,432 ms fresh and 11 ms cached). The [evaluation API smoke report](smoke-gemini-evaluation-api.json) independently verifies the live dashboard's evaluation endpoint and persisted report. The local Docker deployment is running in Gemini mode.

Read [the project journal](notes/PROJECT_JOURNAL.md) for the development milestones, engineering rationale, implementation detail, deployment and troubleshooting record.
