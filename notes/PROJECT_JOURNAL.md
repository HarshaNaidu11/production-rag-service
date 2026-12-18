# Atlas — Production RAG Service engineering journal

The second project in the portfolio sequence builds a production-style retrieval-augmented generation service. It focuses on the system-engineering problems AI teams encounter while shipping retrieval applications: scoped access, ingestion and indexing, retrieval quality, model cost, cache correctness, evaluation, monitoring and reproducible deployment. This journal describes the engineering decisions and the verified development milestones.

## 1. Objective and project setup

The student chose this project after completing Reviewbot. They requested a separate Downloads folder, a complete working implementation, Docker deployment, tests, evaluation, documentation and a private GitHub repository. The student selected a new Gemini API key for Project 2. The application also supports an offline mode so its full data and API flow is testable without relying on network or quota.

- Local project: `C:\Users\nhars\Downloads\production-rag-service`
- Source: [HarshaNaidu11/production-rag-service](https://github.com/HarshaNaidu11/production-rag-service)
- Dashboard: [http://127.0.0.1:8003/](http://127.0.0.1:8003/)
- Grafana: [http://127.0.0.1:3003/](http://127.0.0.1:3003/)
- Prometheus: [http://127.0.0.1:9093/](http://127.0.0.1:9093/)

The host already had a verified Docker Desktop/WSL environment from Project 1. This deployment uses its own project/network/volumes and different host ports so both applications can coexist. Local credentials are stored in `.env`, excluded by Git and the Docker build context. The folder was created in Downloads early so the student could enter the API key directly into it.

## 2. Requirements and choices

| Requirement | Implementation and rationale |
|---|---|
| Async-friendly HTTP backend | FastAPI with synchronous database and provider operations in its worker threadpool; easy typed API contracts. |
| Multi-tenant document isolation | Database-backed tenant and user identity, mandatory scoped SQL, composite document/chunk foreign key, JWT and admin/reader roles. |
| Database persistence | PostgreSQL 16 and pgvector store documents, chunk text, vectors, revision, query usage, and evaluations. Alembic initializes the schema. |
| Hybrid retrieval | PostgreSQL full-text + cosine similarity combine complementary signals using reciprocal rank fusion. A query-coverage reranker prioritizes direct relevance. |
| Embeddings and generation | Native Gemini support with explicit 768-dimensional embeddings and structured evidence claims; deterministic offline implementation for repeatable tests. |
| Semantic caching | PostgreSQL cache keeps the original evidence with a revision and pipeline key. Redis supplies distributed rate limits. |
| Observability | JSON HTTP logs, durable per-query metrics, Prometheus service metrics and provisioned Grafana panels. |
| Deployment | Python 3.12 slim, Compose services, loopback host bindings, named volumes, non-root API user. |
| Frontend | Responsive HTML/CSS/JS served by FastAPI with authentication, library, query, evaluation, monitoring and membership views. |
| Evaluation | Reproducible comparison of two chunk/prompt pipelines, both using the same synthetic ground truth and bypassing cache. |
| CI | GitHub Actions unit and PostgreSQL/Redis Compose integration tests, offline evaluation artifact. |

The project uses an exact cosine ranking within the tenant-scoped candidate set, avoids approximate filtered-search loss at this dataset size, and defines a future HNSW index. PostgreSQL text search uses its native `ts_rank_cd` scoring instead of a dedicated BM25 dependency. The reranker is a deterministic query-coverage heuristic. This gives an understandable baseline that can later be compared against learned reranking.

## 3. Architecture and lifecycle

```mermaid
flowchart TD
    U[Browser] --> A[FastAPI]
    A --> J[JWT verification and database role lookup]
    J --> R[(Redis rate limit)]
    J --> I[Admin document ingestion]
    I --> CH[Chunk text and encode]
    CH --> P[(Postgres pgvector)]
    J --> Q[Question]
    Q --> C[Exact cache]
    C -->|hit| O[Answer and citations]
    C -->|miss| E[Query embedding]
    E --> S[Semantic cache]
    S -->|hit| O
    S -->|miss| H[Lexical and cosine candidate search]
    H --> F[Rank fusion and coverage rerank]
    F --> G[Gemini structured claims]
    G --> V[Validate source ID and exact quote]
    V --> O
    O --> P
    A --> M[Prometheus]
    M --> GR[Grafana]
```

### Document ingestion

1. The administrator submits title, text and chunking version. Inputs are bounded and checked for invalid text. The service checks the tenant's content hash to detect identical document submissions.
2. The chunker creates preserving-source character ranges, preferring whitespace boundaries and overlapping successive windows. Compact uses 700 characters and 100 overlap, expanded uses 1,400 characters and 200 overlap.
3. The embedding adapter sends the text chunks in batches of at most 32 for native Gemini document-purpose embeddings. Offline mode uses normalized, deterministic signed hash features. Both use 768 dimensions.
4. After external work completes, a transaction locks the tenant row, checks duplicates again, and writes the document and all chunk vectors together. An identical document with a different chunking strategy or embedding model is reindexed under its existing ID. The corpus revision increases and answer-cache records are removed in the same transaction.
5. Each chunk retains its tenant and document ID, ordinal, content and original character offsets. PostgreSQL automatically builds a generated English text-search vector.

### Query and retrieval

1. The API validates the JWT signature, registered issuer, audience and expiry, then confirms the current user and tenant in PostgreSQL. A Redis Lua fixed-window counter enforces tenant and endpoint-specific request limits.
2. The query snapshots the tenant revision and checks exact normalized-query cache entries for the current pipeline signature. On a hit the persisted answer and citations are returned without model or embedding calls.
3. For a miss, embed the question with the query retrieval task type. Check the nearest scoped cache candidates. A candidate requires 0.97 cosine similarity and conservative ordered-token, number and negation checks. A semantic hit skips generation, although a query embedding has been computed.
4. If no safe hit, search English full-text ranks and exact cosine distance over that tenant and embedding model. Each branch selects up to 20 candidates. Reciprocal rank fusion adds `1/(60 + rank)` for each ranking, then query-term coverage adds a bounded second-stage reranking signal. Keep up to five passages.
5. The model gets a bounded question and passage objects including chunk IDs and text. The strict prompt instructs it to make supported claims only, preserve qualifiers and return an empty array where the evidence is insufficient. The baseline prompt uses the common JSON format and evidence instructions.
6. The API validates every model claim's source ID and quoted text. Quotes must occur exactly in the retrieved source chunk and satisfy length bounds. The answer joins accepted claims with numbered citations and source offsets. No accepted claims yields an abstention. Citation validation proves provenance of the quoted text, while claim entailment remains an evaluation concern.
7. A result with citations may be cached only if its corpus revision is still current. The query run records latency, tokens, estimated cost, cache status, citation count and abstention. Prometheus updates bounded-cardinality counters and histograms. The dashboard exposes the current workspace's query history and results.

### Persistence

| Table | Meaning |
|---|---|
| `tenants` | Workspace identity and monotonically changing corpus revision. |
| `users` | Unique normalized email, password hash, tenant and role. |
| `documents` | Title, content, tenant, chunking version, content hash and embedding signature. |
| `chunks` | Tenant/document constrained source passages, offsets, vector and generated text-search index. |
| `answer_cache` | Tenant, revision, pipeline, exact/semantic key and answer/citation JSON. |
| `query_runs` | Durable operational metadata and aggregate statistics per tenant. |
| `evaluations` | JSON reports of benchmark runs associated with the initiating tenant. |

The Alembic `001_initial` migration creates the vector extension, tables, foreign keys and indexes. The application executes parameterized SQL through SQLAlchemy. Source chunks have a composite foreign key `(tenant_id, document_id)` referencing the corresponding tenant-scoped document. All access paths identify the tenant from verified user membership, not from a caller-supplied body field.

## 4. Authentication, isolation and operational limits

Workspace registration requires a separately generated bootstrap token. Each workspace starts with an admin, who may add members as admin or reader. Passwords use random salts and scrypt. JWTs expire after two hours, and authorization rechecks the membership and role in the database. Readers can query and list documents and see their own tenant's usage. Admins can additionally ingest and delete documents, create members and run/read evaluation reports. Requests lacking valid authorization receive HTTP 401; forbidden role actions receive 403; deleting another tenant's document returns 404. Redis counters are incremented with an atomic Lua script and expire after 60 seconds. A failed Redis rate limiter returns 503.

Rate limits default to 60 authenticated operations per minute per tenant, with stricter endpoint-specific limits for ingestion, questions and evaluation. Authentication calls are limited by source address. Body size is capped at 500,000 bytes (including streamed requests), document text at 50,000 characters and question text at 1,000 characters. Validation error bodies omit submitted credential inputs. The API emits JSON request records containing route templates, duration, status and HTTP method, avoiding prompts, secrets and document content. The local deployment uses loopback-only published ports; storage endpoints remain internal. Long-running services use named volumes and restart policies. Private documents sent to a live model leave the local environment, so provider selection and data privacy remain relevant.

## 5. Evaluation design

The benchmark is intentionally transparent. Four synthetic policy documents include distractor facts and repeated background administration material to produce multi-chunk corpora. There are four labeled answerable questions and a fifth unanswerable question. Examples include expense limits, severity-one incident response, and audit-log retention. Each comparison variant creates its own temporary tenant and indexes the complete corpus with its chunk configuration. Queries bypass the cache. Temporary tenants are deleted through a `finally` block after each variant; the initiating workspace receives only a report.

| Metric | Calculation |
|---|---|
| Recall@5 | Fraction of answerable cases whose expected document appears among five retrieved chunks. |
| Citation accuracy | Fraction of returned citations with both expected document title and expected evidence phrase. |
| Faithfulness proxy | Fraction of all cases with the expected phrase and supporting citation, or proper abstention for the unanswerable question. |
| p50/p95 latency | Median and nearest-rank p95 of question-pipeline durations. |
| Cost estimate | Reported model token counts multiplied by configured prices per million, plus separately recorded ingestion cost. |

The two evaluated configurations change chunking and prompt together. They compare end-to-end variants, so separate ablations would be needed to isolate the causal effect of each individual setting. The labeled faithfulness proxy is deliberately measurable and reproducible; it is not a human judgment of all possible paraphrases. Gemini's actual free-tier availability and usage reporting depend on the provider configuration. Missing embedding usage is represented by zero reported embedding tokens.

## 6. Development timeline

1. **Bootstrap.** Inspected the existing Docker environment and created an independent project structure. Chose the same core backend ecosystem as Project 1 for continuity, with PostgreSQL/pgvector, Redis, native Gemini and Compose.
2. **Schema and auth.** Implemented the database migration, tenant-scoped membership and document relationships, JWT verification, scrypt password storage and role checks. Added rate limiting and isolated registration configuration.
3. **AI pipeline.** Built the deterministic and native Gemini adapters, chunk boundaries, vector storage, scoped hybrid retrieval, rank fusion and reranking. Implemented structured claim generation, exact citation evidence checks, abstention and revision-scoped cache invalidation.
4. **Application and dashboard.** Implemented endpoints for registration, login, workspace membership, document ingestion/delete, questions, aggregate usage and evaluations. Built a responsive browser dashboard with an evidence-based answer panel, document library, comparison cards, query observability and member creation.
5. **Infrastructure.** Added Dockerfile, non-root app runtime, Compose migrations, PostgreSQL, Redis, FastAPI, Prometheus and Grafana. Provisioned the datasource and dashboard. Created a separate Downloads project and generated a secret `.env` without exposing secret values. Selected ports 8003, 3003 and 9093 to avoid conflicts with Reviewbot and default service ports.
6. **Private repository.** Created `HarshaNaidu11/production-rag-service` as private with an initially empty history, as requested by the student.
7. **Container bootstrap.** Docker Engine 29.8.0 responded. The initial Compose deployment pulled Prometheus and Grafana images, built the API and migration images, initialized four persistent volumes and the project network, ran Alembic successfully and started all five long-running service containers. API, PostgreSQL and Redis health checks passed. The migration service exited zero as expected.
8. **Testing.** A preliminary attempt to run tests with Project 1's virtual environment exposed its missing Prometheus dependency, because the two projects have different dependency sets. The new Docker image installed its own requirements. The initial full test run passed seven tests, including two tests exercising the actual PostgreSQL/Redis services. The new-project environment requires no changes to Project 1's dependencies.
9. **Final offline verification.** Added a mocked native Gemini contract test and a running-service HTTP smoke runner. The resulting eight-test suite passed. The HTTP smoke test created an isolated workspace, uploaded a synthetic travel policy, asked the service for its lodging cap, received the supported answer `$80 per night` with a verbatim citation, and repeated the question for an exact cache hit. The saved smoke report records 27 ms for the fresh offline answer and 7 ms for the cached answer. The workspace was cleaned up.
10. **Evaluation and observability.** Saved the complete offline comparison as `evaluation-offline.json`. Both variants retrieved the expected source for all four answerable questions and correctly abstained from the fifth. Prometheus reported its API scrape target `up`. Grafana 12.1.1 reported a healthy database and the provisioned dashboard contained seven panels; the Prometheus API returned six HTTP request metric series at verification time.
11. **Browser validation.** Signed in through the deployed browser dashboard with a disposable test workspace, indexed a synthetic office policy, queried its weekday access time, and received an answer with exact quoted source and character offsets. Ran the offline evaluation through the Evaluation lab and verified both comparison cards. During this review, the sign-out behavior was improved to clear workspace-specific answers, citations, documents, evaluation results, form inputs and metrics from browser memory and reject responses from obsolete sessions. The test workspace was isolated from user data.
12. **Source publication and CI.** Rebuilt and verified the final local containers, removed the disposable UI workspace, and pushed the initial implementation and measurement artifacts to the private repository's `main` branch at `aea3181`. The independent [GitHub Actions test and container smoke workflow](https://github.com/HarshaNaidu11/production-rag-service/actions/runs/50278048902) completed successfully in 1m 23s and uploaded the offline evaluation artifact.
13. **Live Gemini activation.** The student entered a new Gemini key locally and selected `MODEL_MODE=gemini`. The API container was recreated with that configuration while its PostgreSQL and Redis volumes remained in place. The database migration exited successfully, the API, PostgreSQL and Redis health checks passed, and `/health` reported `gemini` mode. The live HTTP smoke test called the native Gemini Embedding 001 API during document ingestion and question embedding, retrieved the supporting passage, and generated an answer with Gemini 3.5 Flash-Lite. It correctly answered that domestic lodging reimbursement is capped at $80 per night and cited the exact sentence from the uploaded policy. The fresh request took 1,432 ms with 264 input tokens and 71 output tokens. An exact repeat took 11 ms and reused the answer and citation without another generation request. The temporary workspace was removed.
14. **Live evaluation.** The complete evaluation ran against the configured native Gemini generation and embedding APIs using a separate synthetic corpus for each variant. Both configurations answered every labeled question correctly, retrieved the expected document for every answerable question, cited the correct evidence and abstained on the unsupported Wi-Fi password question. Eight labeled citations across the two variants were correct. The complete case-level report was saved to `evaluation-gemini.json`. No user documents or credentials appear in the report.
15. **Provider reliability.** A subsequent live HTTP evaluation attempt received a Gemini HTTP 503, which the API surfaced as a controlled HTTP 502. The provider adapter was improved to retry selected transient HTTP status codes and connection failures up to three attempts, with exponential delays and support for short `Retry-After` values. A provider-requested delay longer than 15 seconds, permanent authorization errors and ambiguous read failures surface an error rather than retrying indefinitely. Two focused regression tests verified the retry sequence, delay handling and permanent-error behavior. The updated service was rebuilt in Docker and all ten automated tests passed.
16. **Live evaluation API and persistence.** The deployed `POST /api/evaluations` then completed in Gemini mode with HTTP 201 in a disposable workspace. `GET /api/evaluations` returned HTTP 200 with the identical persisted report. The two configurations again scored 100% on all three labeled benchmark metrics. Their independent p95 measurements were 2,136 ms and 4,274 ms. The workspace was removed and verification was saved to [smoke-gemini-evaluation-api.json](../smoke-gemini-evaluation-api.json). This establishes that the dashboard's evaluation backend operates with the real model and persists its result.

## 6.1 Saved offline results

| Metric | Compact / baseline | Expanded / strict |
|---|---:|---:|
| Recall@5 | 100% | 100% |
| Citation accuracy | 100% | 100% |
| Faithfulness proxy | 100% | 100% |
| p50 latency | 27 ms | 23 ms |
| p95 latency | 28 ms | 26 ms |
| Query estimated cost | $0 | $0 |

These are the measured values from the small deterministic offline corpus. In offline mode the answer generator extracts source sentences and does not call a model or consume provider tokens. See [evaluation-offline.json](../evaluation-offline.json) and [smoke-offline.json](../smoke-offline.json).

## 6.2 Saved live Gemini results

| Metric | Compact / baseline | Expanded / strict |
|---|---:|---:|
| Cases correct | 5/5 | 5/5 |
| Recall@5 | 100% | 100% |
| Citation accuracy | 100% (4/4) | 100% (4/4) |
| Faithfulness proxy | 100% | 100% |
| p50 latency | 1,404 ms | 1,626 ms |
| p95 latency | 1,822 ms | 2,659 ms |
| Generation input tokens | 6,340 | 8,354 |
| Generation output tokens | 386 | 374 |
| Estimated ingestion and query cost with configured rates | $0 | $0 |

The compact configuration achieved the same labeled accuracy with fewer input tokens and lower measured latency in this run. Both variants change chunking and prompt, so this comparison evaluates the combined configurations on five cases. The free-tier cost estimate is based on locally configured zero prices. The embedding provider did not report token usage, which the reports represent with zero embedding tokens. See [evaluation-gemini.json](../evaluation-gemini.json) and [smoke-gemini.json](../smoke-gemini.json).

## 7. Operations and troubleshooting

The workflow in [README.md](../README.md) explains startup, dashboard registration, API and benchmark commands. Key local checks are `docker compose ps --all`, `docker compose logs -f api`, `docker compose exec postgres pg_isready -U rag -d rag`, `docker compose exec redis redis-cli ping`, and the public-health endpoint on port 8003. The Grafana provisioned datasource reads metrics from `http://prometheus:9090` inside the network. If the model changes, reindex affected source documents because embeddings are model-specific. If Gemini returns quota or authentication errors, inspect provider settings and available quota, or use offline mode for local demonstration. The provider adapter surfaces controlled errors without returning raw provider responses or keys.

## 8. Learning the implementation

Start at `app/main.py` for API contracts and dependencies, then `app/auth.py` and `app/database.py`. Read `app/retrieval.py` to understand ingestion, chunking and ranking, `app/model.py` for provider contracts and `app/service.py` for caching, validation, metrics and orchestration. `app/evaluation.py`, `app/evaluate.py`, `app/smoke.py` and the `tests` directory explain experimentation and verification. `compose.yaml`, `Dockerfile`, `migrations`, `ops` and `.github/workflows` show infrastructure and CI. The integrated browser dashboard is `app/dashboard.html`.

## 9. Deployment scope

The selected deployment is a local Docker environment. The service handles plain text and Markdown-like text ingestion, and requires a model key to generate live Gemini answers. Full-text and exact vector ranking are appropriate for the bounded local corpus; large-scale deployment should benchmark index tuning and approximate retrieval. The evaluation is small and synthetic. A hosted HTTPS ingress, enterprise identity integration, continuous remote rollout, richer document formats, robust distributed background ingestion, larger independent evaluations and learned rerankers would be separate future improvements.


## 10. Dashboard design update

The student requested a more polished, organized visual interface. Atlas was redesigned with a light ivory/slate surface, deep navy navigation, indigo accents, green success states, clear typography, responsive metric cards and a persistent light/dark theme switch. The workspace uses a dedicated sidebar, an organized query and answer layout with readable citations, a document indexing form and indexed document table, prominent evaluation actions, and a focused observability view. Desktop layouts organize questions/answers and document indexing/library side by side when space permits. The mobile layout uses a scrollable navigation row and contained tables; visual checks at a 390-pixel viewport confirmed no page-level horizontal overflow. The sign-in form becomes a compact single card on narrow devices.

The API container was rebuilt with the UI. Browser testing used a disposable synthetic workspace and verified the Gemini answer for 24 paid leave days, exact source citation, an exact cache hit after redeployment (11 ms), evaluation-card rendering, library navigation and both themes. The offline benchmark completed from the redesigned dashboard. The disposable workspace and its reports were removed. The deployed health endpoint reported Gemini mode and retained the application's PostgreSQL storage.


The student also requested a more restrained, task-specific visual style. A follow-up revision simplified the sign-in page and workspace chrome, changed the summary cards into a compact metrics table, removed decorative navigation glyphs, and replaced the evaluation progress cards with a comparative table of actual measured results and expandable per-case details. Browser verification completed the offline benchmark with both configurations displayed in the comparison table and generated a grounded live Gemini answer from a disposable incident handbook. A phone-sized view showed no page-level horizontal overflow. Test data was removed, and the live API remained healthy in Gemini mode.

## 11. Independent methodology evaluation

The student requested isolated evaluations after the initial combined chunking/prompt experiment. This update establishes a single production control and changes one factor per cold-query variant. The evaluation consists of a larger synthetic corpus with seven policy documents, including administrative background text, contradictory fictional training policies and an obsolete proposal. Six answerable questions have an expected source title and answer phrase. Two unsupported questions test whether the system abstains. Each variant repeats those same eight cases, suppresses answer caching, and uses the same top-five retrieval limit. The benchmark uses temporary evaluation tenants and deletes them in a finally block, preserving ordinary workspaces and their documents.

| Experiment | Direct reference | Controlled change |
|---|---|---|
| Production control | — | Compact 700/100 chunks, whitespace-aware boundaries, hybrid reciprocal rank fusion and query-coverage reranking, strict prompt, native Gemini embedding and generation |
| Lexical only | Control | PostgreSQL full-text scoring alone |
| Dense only | Control | Cosine rank alone |
| Hybrid RRF | Control | Remove the reranker |
| Larger chunks | Control | Increase chunk size to 1,400 with overlap still 100 |
| Expanded overlap | Larger chunks | Increase overlap from 100 to 200 at the same 1,400 size |
| No overlap | Control | Remove overlap from 700-character chunks |
| Fixed boundary | Control | Disable whitespace-aware splitting at 700/100 |
| Baseline prompt | Control | Remove the strict evidence instructions |
| Local hashed embeddings | Control | Replace native embeddings with local hashed features while retaining Gemini generation |
| Local extractive generation | Control | Replace Gemini generation with the local extractive algorithm while retaining native embeddings |

The lexical-only cold path avoids an unnecessary query embedding. The two model settings can be varied independently because embedding signatures control indexed documents and cache namespaces. The evaluator reuses each indexed corpus across comparisons sharing its chunking and embedding configuration. Offline runs use hashed embeddings and extractive generation throughout, so the prompt and two provider comparisons are explicitly skipped in that mode.

The evaluator now records document recall@5, passage-level evidence recall@5, reciprocal rank of the first supporting passage, labeled citation accuracy, answer-and-evidence correctness, unsupported-question abstention, p50 and nearest-rank p95 latency, reported tokens, successful generation and embedding calls, estimated cost, chunk count and indexing time. Document recall alone can hide failure to retrieve the correct passage of a document. The correctness proxy requires the labeled phrase in both the answer and an appropriate citation. It measures defined labels and does not establish general semantic entailment.

The cache experiment uses three answerable anchors. Each policy primes the anchors, then repeats each question exactly and with a polite near-duplicate, giving six timed replay cases. The three policies are disabled, exact-only, and exact plus semantic. Priming is separately measured. The production semantic policy retains the 0.97 cosine threshold and existing similarity safeguards. Exact cache hits bypass both embedding and generation, while semantic hits require an embedding and bypass generation.

The citation experiment passes ten labeled candidate claims through a structural nonempty-field filter and the actual source-provenance validator. Probes include unknown sources, fabricated quotations, quotations from the wrong source, missing/oversized/short quotations and an authentic quotation paired with a misleading claim. The last probe exposes an existing limitation of exact substring validation.

The dashboard now organizes these comparisons into quality, latency/resource usage, case-level evidence, paired cache analysis and citation validation. The saved report selector includes published synthetic reference reports and tenant-specific historical runs. A methodology filter narrows the tables, and the suite selector allows focused reruns. CLI `--suite` selects the same experiments. Live benchmark requests are paced outside the measured query timing to respect provider request limits. Following a transient provider failure during the first attempt, a fingerprinted atomic JSON checkpoint and bounded evaluation-level retry were implemented so completed variants can be reused. The checkpoint should remain in the same running container until the benchmark completes.

### Offline measurements

| Variant | Document / evidence R@5 | Evidence MRR | Citation accuracy | Correct | p95 ms |
|---|---:|---:|---:|---:|---:|
| Production control | 100 / 100% | 1.000 | 85.7% | 7/8 | 22 |
| Lexical only | 100 / 100% | 0.917 | 71.4% | 6/8 | 20 |
| Dense only | 100 / 100% | 0.917 | 71.4% | 6/8 | 47 |
| Fusion, no reranker | 100 / 100% | 0.917 | 71.4% | 6/8 | 18 |
| Larger chunks | 100 / 100% | 1.000 | 71.4% | 6/8 | 27 |
| Expanded overlap | 100 / 100% | 1.000 | 71.4% | 6/8 | 16 |
| No overlap | 100 / 100% | 0.806 | 71.4% | 6/8 | 23 |
| Fixed boundary | 100 / 100% | 0.917 | 71.4% | 6/8 | 35 |

The offline control obtained the most correct answers and the highest citation accuracy in this run. All eight configurations retrieved the labeled document and passage for each answerable case. Each abstained on one of two unsupported cases. Exact-only caching hit three of six replays, while the semantic policy hit all six (three exact and three semantic). All three policies answered six of six replay probes correctly. These runs used zero remote generation calls. The citation validator achieved 90% accuracy, 66.7% precision and 100% recall (one false accept), compared with 40% accuracy, 25% precision and 100% recall (six false accepts) for structural checks. The outstanding false accept paired an authentic quote with an inconsistent paraphrase. All 12 local unit and integration tests passed.

The corpus is intentionally small and controlled. Equal-score ranking uses database identifiers as tie-breakers, so newly indexed corpora may rank tied passages differently. Provider output and latency can vary, and the evidence-phrase label may miss correct paraphrases. These measurements support conclusions about this particular workload. Exact-quote checks do not guarantee that a claim follows from its quote. Full case evidence and timing are retained in the published JSON reports.

### Live Gemini cold-query measurements

The live benchmark used `gemini-3.5-flash-lite` for answer generation and `gemini-embedding-001` with 768 dimensions for vector retrieval. The table reports the actual completed eight-case runs. All variants retrieved the expected document and evidence for all six answerable cases.

| Variant | Evidence MRR | Citation accuracy | Correct | p95 ms | Input tokens | Generation / query embedding calls |
|---|---:|---:|---:|---:|---:|---:|
| Production control | 0.917 | 100% | 8/8 | 14,558 | 10,290 | 8 / 8 |
| Lexical only | 0.806 | 100% | 8/8 | 22,393 | 9,138 | 8 / 0 |
| Dense only | 0.833 | 100% | 8/8 | 12,543 | 10,322 | 8 / 8 |
| Fusion, no reranker | 0.806 | 100% | 8/8 | 6,875 | 10,299 | 8 / 8 |
| Larger chunks | 1.000 | 100% | 8/8 | 6,175 | 13,264 | 8 / 8 |
| Expanded overlap | 1.000 | 100% | 8/8 | 39,364 | 13,358 | 8 / 8 |
| No overlap | 0.833 | 100% | 8/8 | 27,484 | 10,098 | 8 / 8 |
| Fixed boundary | 0.917 | 100% | 8/8 | 6,388 | 10,223 | 8 / 8 |
| Baseline prompt | 0.917 | 100% | 8/8 | 13,805 | 10,042 | 8 / 8 |
| Hashed embeddings | 0.917 | 100% | 8/8 | 14,552 | 10,155 | 8 / 0 |
| Extractive generation | 0.917 | 71.4% | 6/8 | 753 | 0 | 0 / 8 |

Hybrid reranking increased evidence MRR from 0.806 for fusion alone to 0.917 in the production control. Lexical search saved all eight query embedding calls and dense retrieval improved the relative ranking compared with lexical search. Larger chunks improved MRR to 1.000 with about 29% more generation input tokens and seven indexed chunks versus seventeen. Each document fit within the 1,400-character chunk size in these runs, so increasing overlap from 100 to 200 at that size did not alter the indexed chunks. The six answerable retrieval cases showed an effective overlap comparison at 700 characters, where disabling overlap reduced MRR from 0.917 to 0.833 and produced fourteen chunks. The baseline prompt and hashed embedding variant matched the control on the small labeled sample, and fixed boundaries also tied its live quality metrics. The extractive alternative reduced accuracy to 75% and was far faster, even while retaining native embeddings. Each live generative variant correctly abstained on both unsupported queries.

These p95 measurements are the slowest of eight observations for each variant, and provider response times varied substantially across requests. The large p95 differences between configurations therefore cannot establish an intrinsic latency ordering. Input-token usage, successful provider calls, index size, and evidence ranks offer more directly attributable comparisons. The existing production defaults are retained pending a larger benchmark with longer documents, more paraphrases and a broader range of realistic questions.

### Live cache measurements

| Policy | Exact / semantic hits | Correct replays | p50 ms | p95 ms | Generation calls | Embedding calls |
|---|---:|---:|---:|---:|---:|---:|
| Disabled | 0 / 0 | 6/6 | 5,521.5 | 18,322 | 6 | 6 |
| Exact only | 3 / 0 | 6/6 | 1,020.5 | 4,489 | 3 | 3 |
| Exact and semantic | 3 / 3 | 6/6 | 327 | 1,212 | 0 | 3 |

Every policy used three priming generation calls, excluded from replay counts. The exact and semantic cache eliminated all six replay generation calls and half of replay embedding calls while producing six correct answers. Its measured replay p95 was 93.4% lower than the disabled policy in this run. This result applies to the deliberately conservative near-duplicate workload. The validation experiment reproduced the offline results. The configured estimated cost was zero for all variants, reflecting the local free-tier rates. Spending comparisons should use measured successful calls and tokens when prices are zero.

Complete measured reports: [live Gemini](../app/benchmarks/ablation-gemini.json) and [offline](../app/benchmarks/ablation-offline.json). The dashboard includes both as reference reports and retains prior workspace-specific evaluations. The JSON files contain individual results for every question, citation validation probe and cache replay.

Final verification rebuilt the Docker API in Gemini mode with both complete reference reports. The authenticated reference endpoint returned 11 live variants, eight offline variants, three cache policies and ten validation probes per report. A focused validation API run persisted successfully. Browser testing verified the selected Gemini report, visible quality and resource tables, cache and validation filters, and the offline report switch. The disposable verification workspace was deleted. The API, PostgreSQL and Redis were healthy, and Grafana and Prometheus remained running.
