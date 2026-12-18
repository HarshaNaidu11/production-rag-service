from collections import defaultdict
import re
import hashlib
from uuid import uuid4

from sqlalchemy import text

from app.database import row, rows
from app.model import terms, vector_text

CHUNK_VERSIONS = {"compact": (700, 100), "expanded": (1400, 200),
                  "wide-fixed-overlap": (1400, 100), "no-overlap": (700, 0), "fixed-boundary": (700, 100)}
PROMPT_VERSIONS = {"baseline", "strict"}
RETRIEVAL_MODES = {"lexical", "dense", "hybrid", "hybrid_rerank"}


def chunk_document(content, version):
    size, overlap = CHUNK_VERSIONS[version]
    start = 0
    chunks = []
    while start < len(content):
        end = min(len(content), start + size)
        if end < len(content) and version != "fixed-boundary":
            boundary = max(content.rfind("\n", start + size // 2, end), content.rfind(" ", start + size // 2, end))
            if boundary > start:
                end = boundary + 1
        if content[start:end].strip():
            chunks.append((start, end, content[start:end]))
        if end == len(content):
            break
        start = end - overlap
    return chunks


def ingest(engine, tenant, title, content, version, provider):
    digest = hashlib.sha256(content.encode()).hexdigest()
    signature = provider.settings.model_signature
    with engine.connect() as conn:
        found = row(conn, "SELECT id,chunk_version,embedding_model FROM documents WHERE tenant_id=:tenant AND content_hash=:digest", tenant=tenant, digest=digest)
    if found and found["chunk_version"] == version and found["embedding_model"] == signature:
        return str(found["id"]), False
    chunks = chunk_document(content, version)
    vectors = provider.embed([chunk[2] for chunk in chunks])
    document = str(uuid4())
    with engine.begin() as conn:
        row(conn, "SELECT id FROM tenants WHERE id=:tenant FOR UPDATE", tenant=tenant)
        existing = row(conn, "SELECT id,chunk_version,embedding_model FROM documents WHERE tenant_id=:tenant AND content_hash=:digest", tenant=tenant, digest=digest)
        if existing and existing["chunk_version"] == version and existing["embedding_model"] == signature:
            return str(existing["id"]), False
        if existing:
            document = str(existing["id"])
            conn.execute(text("DELETE FROM chunks WHERE tenant_id=:tenant AND document_id=:id"), {"tenant": tenant, "id": document})
            conn.execute(text("UPDATE documents SET chunk_version=:version,embedding_model=:model,title=:title WHERE tenant_id=:tenant AND id=:id"),
                         dict(version=version,model=signature,title=title,tenant=tenant,id=document))
        else:
            conn.execute(text("""INSERT INTO documents(id,tenant_id,title,content,content_hash,chunk_version,embedding_model)
                VALUES (:id,:tenant,:title,:content,:digest,:version,:model)"""), dict(id=document, tenant=tenant, title=title, content=content,
                digest=digest, version=version, model=signature))
        conn.execute(text("""INSERT INTO chunks(id,tenant_id,document_id,ordinal,start_offset,end_offset,content,embedding)
            VALUES (:id,:tenant,:document,:ordinal,:start,:end,:content,CAST(:embedding AS vector))"""), [dict(id=str(uuid4()), tenant=tenant,
            document=document, ordinal=i, start=start, end=end, content=content_part, embedding=vector_text(vector))
            for i, ((start, end, content_part), vector) in enumerate(zip(chunks, vectors, strict=True))])
        bump_revision(conn, tenant)
    return document, True


def bump_revision(conn, tenant):
    conn.execute(text("UPDATE tenants SET revision=revision+1 WHERE id=:tenant"), {"tenant": tenant})
    conn.execute(text("DELETE FROM answer_cache WHERE tenant_id=:tenant"), {"tenant": tenant})


def delete_document(engine, tenant, document):
    with engine.begin() as conn:
        row(conn, "SELECT id FROM tenants WHERE id=:tenant FOR UPDATE", tenant=tenant)
        deleted = conn.execute(text("DELETE FROM documents WHERE tenant_id=:tenant AND id=:document"), {"tenant": tenant, "document": document}).rowcount
        if deleted:
            bump_revision(conn, tenant)
        return bool(deleted)


def retrieve(conn, tenant, query, vector, model_signature, limit=5, *, mode="hybrid_rerank"):
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"Unsupported retrieval mode: {mode}")
    # Exact scoped cosine ranking guarantees recall within a tenant. The HNSW index is available for future approximate retrieval.
    columns = "c.id::text AS id, c.document_id::text AS document_id, d.title, c.ordinal, c.start_offset, c.end_offset, c.content"
    scope = "FROM chunks c JOIN documents d ON d.id=c.document_id AND d.tenant_id=c.tenant_id WHERE c.tenant_id=:tenant AND d.embedding_model=:model"
    lexical_query = " | ".join(sorted(set(re.findall(r"[a-z0-9]+", query.casefold())))[:50])
    params = {"tenant": tenant, "query": lexical_query, "model": model_signature}
    lexical = list(rows(conn, f"SELECT {columns} {scope} AND c.search_vector @@ to_tsquery('english', :query) ORDER BY ts_rank_cd(c.search_vector,to_tsquery('english',:query)) DESC,c.id LIMIT 20", **params)) if lexical_query and mode != "dense" else []
    if mode == "lexical":
        return [dict(candidate) for candidate in lexical[:limit]]
    params["vector"] = vector_text(vector)
    semantic = list(rows(conn, f"WITH scoped AS MATERIALIZED (SELECT {columns},c.embedding {scope}) SELECT id,document_id,title,ordinal,start_offset,end_offset,content,embedding <=> CAST(:vector AS vector) AS distance FROM scoped ORDER BY distance,id LIMIT 20", **params))
    if mode == "dense":
        return [{key: value for key, value in candidate.items() if key != "distance"} for candidate in semantic[:limit]]
    scores = defaultdict(float)
    candidates = {}
    for ranking in (lexical, semantic):
        for position, candidate in enumerate(ranking, 1):
            scores[candidate["id"]] += 1 / (60 + position)
            candidates[candidate["id"]] = dict(candidate)
    if mode == "hybrid_rerank":
        question_terms = terms(query)
        # Lightweight second-stage reranker rewards query coverage; rank fusion remains the base signal.
        for key, candidate in candidates.items():
            scores[key] += 0.025 * len(question_terms & terms(candidate["content"])) / max(1, len(question_terms))
    ranked = sorted(candidates.values(), key=lambda candidate: (-scores[candidate["id"]], candidate["id"]))[:limit]
    return [{key: value for key, value in candidate.items() if key != "distance"} for candidate in ranked]


def normalize(question):
    return " ".join(question.strip().split())


def safe_similarity(left, right):
    words = lambda value: re.findall(r"[\w.-]+", value.casefold().rstrip("?!"))
    left_words, right_words = words(left), words(right)
    a, b = set(left_words), set(right_words)
    sensitive = {"no", "not", "never", "without", "except", "before", "after", "less", "more"}
    if (a & sensitive) != (b & sensitive) or {x for x in a if any(c.isdigit() for c in x)} != {x for x in b if any(c.isdigit() for c in x)}:
        return False
    filler = {"please", "tell", "me"}
    return [x for x in left_words if x not in filler] == [x for x in right_words if x not in filler] and len(a & b) / max(1, len(a | b)) >= 0.8
