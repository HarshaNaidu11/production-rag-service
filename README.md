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

Create a workspace on the dashboard with your email, a password of at least 12 characters, a workspace name and `BOOTSTRAP_TOKEN` from your local `.env`. The first user is an administrator. Import a text/Markdown document or paste text into the Document library, choose a chunking version, and ask a question about its contents. Every published citation contains the source title and exact excerpt with character offsets. Open the Evaluation lab to inspect saved benchmark reports, filter by methodology, or run a new isolated comparison. Sign in to Grafana as `admin` using the configured `GRAFANA_PASSWORD`; the **Production RAG Service** dashboard and Prometheus datasource are provisioned automatically.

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
| `GET /api/evaluations/reference` | Admin; read versioned synthetic benchmark reports shipped with the service. |
| `GET /health`, `GET /metrics` | Local service readiness and Prometheus metrics. |

Use `Authorization: Bearer <access_token>` for authenticated routes. The generated OpenAPI page provides request schemas.

## Test and evaluate

```powershell
docker compose run --rm -e RUN_INTEGRATION=1 -v "${PWD}/tests:/srv/rag/tests:ro" api python -m unittest discover -s tests -v
docker compose exec -T api python -m app.smoke
docker compose exec -T api python -m app.evaluate
docker compose exec -T api python -m app.evaluate --use-model --progress --checkpoint /tmp/rag-benchmark.json
docker compose exec -T api python -m app.evaluate --suite retrieval
docker compose exec -T api python -m app.evaluate --suite validation
```

The live command requires the Gemini configuration and available provider quota. A checkpoint saves each completed cold-query variant and the cache suite so the same command can resume after a transient failure. The checkpoint is stored inside the running container. All 12 automated tests passed in the local Compose environment. The unit suite includes token/password validation, embeddings, chunking, exact citation verification, semantic-cache guards, the mocked native Gemini contract and bounded transient-error retry behavior. The integration suite covers authentication, authorization, cross-tenant isolation, duplicate upload, evidence-backed answers, exact and semantic caching, deletion invalidation, evaluation isolation, metrics and HTTP 429 rate limits. The HTTP smoke test exercises the deployed service and cleans up its isolated synthetic workspace. CI runs offline tests and the Compose integration suite on a Linux runner. Free-tier configured prices default to zero and provider-reported embedding tokens may be unavailable.

## Evaluation methodology

The current benchmark uses seven synthetic policy documents with relevant passages, realistic distractors and obsolete or fictional conflicting values. Eight labeled questions include six answerable cases and two deliberately unsupported ones. Each cold-query configuration turns caching off and holds the corpus, questions and other settings constant. The production control uses 700-character whitespace-aware chunks, 100-character overlap, Gemini embeddings, lexical and dense reciprocal-rank fusion, query-coverage reranking and the strict evidence prompt.

| Suite | Isolated comparison |
|---|---|
| Retrieval | Lexical only, dense only, hybrid rank fusion without reranking, production hybrid with reranking |
| Chunking | 700 vs 1,400 characters at 100 overlap, then 100 vs 200 overlap at 1,400 characters, 100 vs zero overlap at 700, fixed vs whitespace-aware boundaries |
| Prompt | Baseline vs strict evidence instructions with retrieval held constant |
| Embedding | Hashed word features vs Gemini embedding with the same generation method |
| Generation | Extractive baseline vs Gemini generation using the same native embeddings |
| Citation validation | Structural checks vs exact source and quote validation on ten fixed candidate claims |
| Cache | Disabled, exact-only and conservative semantic cache, using three primed questions and six repeated probes per policy |

Filter these suites in the dashboard or pass `--suite all`, `retrieval`, `chunking`, `prompt`, `embedding`, `generation`, `validation` or `cache` to the CLI. Offline mode skips the three provider-dependent comparisons, since an offline model cannot independently test them. The live run deliberately spaces query starts to limit request pressure. Each variant records the supporting source and phrase, retrieved titles, supporting passage rank, generated answer and citations, latency, usage, and abstention status. Temporary evaluation workspaces are isolated and removed after completion.

- Document recall@5 checks whether the expected document was retrieved. Evidence recall@5 requires the expected phrase in a retrieved passage. Evidence MRR rewards earlier supporting passages.
- Citation accuracy is the fraction of returned citations containing the labeled source and phrase. The faithfulness proxy requires the expected answer phrase and a supporting citation, or abstention for unsupported questions. This is a narrow labeled correctness measure.
- p95 uses the nearest-rank percentile over eight requests. Pacing and index construction are excluded from request timing. Indexing time and size are recorded separately. Costs use configured token prices, which default to zero for free-tier usage. Provider call counts include successful calls.
- Cache comparisons record exact and semantic hit counts, correctness, generation calls and latency across six replays, with three priming requests accounted for separately. The validation experiment checks the remaining entailment problem using a misleading claim with a real quote.

The reproducible [offline ablation report](app/benchmarks/ablation-offline.json) and [live Gemini ablation report](app/benchmarks/ablation-gemini.json) are available in the Evaluation lab. Earlier [offline](evaluation-offline.json) and [Gemini](evaluation-gemini.json) combined-configuration reports are retained as historical records. The eight-question benchmark is a development comparison on a single synthetic corpus. Rankings and latency may vary across runs, models, corpora and hardware.


### Measured comparison

| Method | Live evidence MRR | Correct cases | Input tokens |
|---|---:|---:|---:|
| Production control | 0.917 | 8/8 | 10,290 |
| Lexical / dense / hybrid without reranking | 0.806 / 0.833 / 0.806 | 8/8 each | 9,138 / 10,322 / 10,299 |
| Larger chunks / expanded overlap | 1.000 / 1.000 | 8/8 each | 13,264 / 13,358 |
| No overlap / fixed boundary | 0.833 / 0.917 | 8/8 each | 10,098 / 10,223 |
| Baseline prompt / hashed embeddings | 0.917 / 0.917 | 8/8 each | 10,042 / 10,155 |
| Extractive generation | 0.917 | 6/8 | 0 |

All variants retrieved the labeled evidence for all six answerable questions. On six cache replay probes, disabled caching required six generation calls (18,322 ms p95), exact-only required three (4,489 ms p95), and exact plus semantic required zero (1,212 ms p95), with six correct replies in each policy. Citation validation reduced false acceptance from six to one of the ten fixed probes. The expanded-overlap configuration indexed the same seven chunks as the larger-chunk configuration because these documents fit inside 1,400 characters. The effective overlap comparison at 700 characters improved evidence rank with overlap. See the journal for individual per-method measurements, interpretation and limitations.
Read [the project journal](notes/PROJECT_JOURNAL.md) for the development milestones, engineering rationale, implementation detail, deployment and troubleshooting record.
