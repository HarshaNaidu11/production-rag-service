import json
from time import perf_counter
from uuid import uuid4

from prometheus_client import Counter, Histogram
from sqlalchemy import text

from app.database import row, rows
from app.model import vector_text
from app.retrieval import normalize, retrieve, safe_similarity

QUERY_LATENCY = Histogram("rag_query_seconds", "RAG query time", ["cache"], buckets=(.05,.1,.25,.5,1,2,5,10,20,45,90))
QUERY_COUNT = Counter("rag_queries", "Completed RAG queries", ["cache", "abstained"])
TOKENS = Counter("rag_model_tokens", "Reported model tokens", ["type"])
COST = Counter("rag_model_cost_usd", "Estimated model cost in USD")


def validated_answer(claims, passages):
    lookup = {item["id"]: item for item in passages}
    claims_out, citations = [], []
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        source = claim.get("chunk_id")
        quote, statement = claim.get("quote"), claim.get("claim")
        if not isinstance(source, str) or source not in lookup or not isinstance(quote, str) or not isinstance(statement, str):
            continue
        passage = lookup[source]
        if not 8 <= len(quote) <= 600 or quote not in passage["content"] or not 1 <= len(statement.strip()) <= 1000:
            continue
        citations.append({"number": len(citations) + 1, "chunk_id": source, "document_id": passage["document_id"], "title": passage["title"],
                          "quote": quote, "start_offset": passage["start_offset"] + passage["content"].index(quote),
                          "end_offset": passage["start_offset"] + passage["content"].index(quote) + len(quote)})
        claims_out.append(f"{statement.strip()} [{len(citations)}]")
    return {"answer": "\n".join(claims_out) if claims_out else "I could not find sufficient evidence in your documents.",
            "citations": citations, "abstained": not claims_out, "retrieved": [{"chunk_id": item["id"], "title": item["title"], "document_id": item["document_id"]} for item in passages]}


def ask(engine, tenant, question, prompt_version, provider, *, allow_cache=True, semantic_cache=True,
        retrieval_mode="hybrid_rerank", include_retrieval_details=False):
    started = perf_counter()
    settings = provider.settings
    signature = settings.model_signature
    pipeline = f"{signature}:{settings.generation_model if settings.model_mode == 'gemini' else 'extractive'}:{prompt_version}:rrf-v1"
    if retrieval_mode != "hybrid_rerank":
        pipeline += f":{retrieval_mode}"
    normalized = normalize(question)
    cache_status, result = "miss", None
    vector = None
    passages = []
    with engine.begin() as conn:
        revision = row(conn, "SELECT revision FROM tenants WHERE id=:tenant FOR SHARE", tenant=tenant)["revision"]
        if allow_cache:
            found = row(conn, "SELECT response FROM answer_cache WHERE tenant_id=:tenant AND revision=:revision AND pipeline=:pipeline AND normalized=:normalized", tenant=tenant, revision=revision, pipeline=pipeline, normalized=normalized)
            if found:
                result, cache_status = found["response"], "exact"
    if result is None:
        if retrieval_mode != "lexical" or allow_cache:
            vector = provider.embed([question], query=True)[0]
        with engine.begin() as conn:
            revision = row(conn, "SELECT revision FROM tenants WHERE id=:tenant FOR SHARE", tenant=tenant)["revision"]
            if allow_cache and semantic_cache:
                candidates = rows(conn, """SELECT response,question,1-(embedding <=> CAST(:vector AS vector)) AS similarity
                    FROM answer_cache WHERE tenant_id=:tenant AND revision=:revision AND pipeline=:pipeline
                    ORDER BY embedding <=> CAST(:vector AS vector) LIMIT 5""", tenant=tenant, revision=revision, pipeline=pipeline, vector=vector_text(vector))
                for candidate in candidates:
                    if candidate["similarity"] >= .97 and safe_similarity(question, candidate["question"]):
                        result, cache_status = candidate["response"], "semantic"
                        break
            if result is None:
                passages = retrieve(conn, tenant, question, vector, signature, mode=retrieval_mode)
        if result is None:
            claims = provider.generate(question, passages, prompt_version) if passages else []
            result = validated_answer(claims, passages)
    usage = provider.usage
    elapsed = round((perf_counter() - started) * 1000)
    cost = usage.cost(settings)
    with engine.begin() as conn:
        current_revision = row(conn, "SELECT revision FROM tenants WHERE id=:tenant FOR SHARE", tenant=tenant)["revision"]
        if allow_cache and vector is not None and cache_status == "miss" and not result["abstained"] and current_revision == revision:
            conn.execute(text("""INSERT INTO answer_cache(id,tenant_id,revision,pipeline,question,normalized,embedding,response)
                VALUES (:id,:tenant,:revision,:pipeline,:question,:normalized,CAST(:vector AS vector),CAST(:response AS jsonb))
                ON CONFLICT (tenant_id,revision,pipeline,normalized) DO NOTHING"""), dict(id=str(uuid4()), tenant=tenant, revision=revision,
                pipeline=pipeline, question=question, normalized=normalized, vector=vector_text(vector), response=json.dumps(result)))
        conn.execute(text("""INSERT INTO query_runs(id,tenant_id,pipeline,cache_status,latency_ms,input_tokens,output_tokens,embedding_tokens,cost_usd,citations,abstained)
            VALUES (:id,:tenant,:pipeline,:cache,:elapsed,:input,:output,:embedding,:cost,:citations,:abstained)"""), dict(id=str(uuid4()),tenant=tenant,
            pipeline=pipeline,cache=cache_status,elapsed=elapsed,input=usage.input_tokens,output=usage.output_tokens,
            embedding=usage.embedding_tokens,cost=cost,citations=len(result["citations"]),abstained=result["abstained"]))
    QUERY_LATENCY.labels(cache_status).observe(elapsed / 1000)
    QUERY_COUNT.labels(cache_status, str(result["abstained"]).lower()).inc()
    for name in ("input_tokens", "output_tokens", "embedding_tokens"):
        TOKENS.labels(name).inc(getattr(usage, name))
    COST.inc(cost)
    response = {**result, "pipeline": pipeline, "cache": cache_status, "corpus_revision": revision, "latency_ms": elapsed,
                "usage": {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens, "embedding_tokens": usage.embedding_tokens,
                          "generation_calls": usage.generation_calls, "embedding_calls": usage.embedding_calls, "embedded_texts": usage.embedded_texts,
                          "cost_usd": cost}}
    if include_retrieval_details:
        response["retrieved_passages"] = passages
    return response
