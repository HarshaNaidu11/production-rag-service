"""Isolated, labeled benchmark comparing chunking and prompt versions."""
from dataclasses import replace
import math
import statistics
from uuid import uuid4

from sqlalchemy import text

from app.model import Provider
from app.retrieval import ingest
from app.service import ask

DOCUMENTS = {
    "Travel policy": "Employees may claim up to $80 per night for domestic lodging. Receipts are required for expenses above $25. Reimbursement requests must be filed within 30 days after travel.",
    "Incident handbook": "For a severity-one incident, page the on-call engineer within 5 minutes. The incident commander sends status updates every 30 minutes. A postmortem is due within 3 business days.",
    "Data retention": "Production audit logs are retained for 180 days. Customer support transcripts are retained for 90 days. Deleted account backups expire after 35 days.",
    "Moonbase distraction": "The training moonbase simulator provides rooms for 40 trainees. Its fictional trip expense limit is $500 per night. The simulator has no connection to company travel policy.",
}
# Create several chunks per document so retrieval across versions is measurable.
BACKGROUND = ("\n\nGeneral administration: team members maintain current contact details and complete onboarding. "
              "Office supplies are replenished on the first Monday of each month. Internal communications are archived in team channels. "
              "Meeting organizers circulate an agenda and record action items. Department coordinators maintain a list of authorized equipment. ")
CASES = [
    ("What is the domestic lodging reimbursement limit per night?", "Travel policy", "$80"),
    ("When must the on-call engineer be paged for a severity-one incident?", "Incident handbook", "5 minutes"),
    ("How long are production audit logs retained?", "Data retention", "180 days"),
    ("What is the deadline for filing reimbursement requests after travel?", "Travel policy", "30 days"),
    ("What is the office Wi-Fi password?", None, None),
]


def run_evaluation(engine, settings, *, use_model=False):
    evaluation_settings = settings if use_model else replace(settings, model_mode="offline")
    results = []
    for chunk_version, prompt_version in (("compact", "baseline"), ("expanded", "strict")):
        tenant = str(uuid4())
        details = []
        ingestion_cost = 0.0
        try:
            with engine.begin() as conn:
                conn.execute(text("INSERT INTO tenants(id,name) VALUES (:id,'Isolated evaluation')"), {"id": tenant})
            for title, content in DOCUMENTS.items():
                with Provider(evaluation_settings) as provider:
                    ingest(engine, tenant, title, BACKGROUND * 3 + "\n\n" + content + BACKGROUND * 2, chunk_version, provider)
                    ingestion_cost += provider.usage.cost(evaluation_settings)
            for question, expected_title, expected_phrase in CASES:
                with Provider(evaluation_settings) as provider:
                    result = ask(engine, tenant, question, prompt_version, provider, allow_cache=False)
                retrieved = [item["title"] for item in result["retrieved"]]
                citations = result["citations"]
                correct_citations = sum(citation["title"] == expected_title and expected_phrase.casefold() in citation["quote"].casefold() for citation in citations) if expected_phrase else 0
                correct = (expected_phrase.casefold() in result["answer"].casefold() and correct_citations > 0) if expected_phrase else result["abstained"]
                details.append({"question": question, "expected_source": expected_title, "expected_phrase": expected_phrase,
                                "answer": result["answer"], "citations": citations, "retrieved_titles": retrieved,
                                "retrieval_hit": expected_title in retrieved if expected_title else None, "correct": correct,
                                "correct_citations": correct_citations, "citation_count": len(citations), "latency_ms": result["latency_ms"], **result["usage"]})
        finally:
            with engine.begin() as conn:
                conn.execute(text("DELETE FROM tenants WHERE id=:id"), {"id": tenant})
        labeled = [case for case in details if case["expected_source"]]
        citation_count = sum(case["citation_count"] for case in details)
        times = sorted(case["latency_ms"] for case in details)
        results.append({"chunk_version": chunk_version, "prompt_version": prompt_version, "mode": evaluation_settings.model_mode,
                        "recall_at_5": sum(case["retrieval_hit"] for case in labeled) / len(labeled),
                        "citation_accuracy": sum(case["correct_citations"] for case in details) / citation_count if citation_count else 0,
                        "faithfulness_proxy": sum(case["correct"] for case in details) / len(details),
                        "p50_ms": statistics.median(times), "p95_ms": times[math.ceil(len(times)*.95)-1],
                        "query_cost_usd": sum(case["cost_usd"] for case in details), "ingestion_cost_usd": ingestion_cost,
                        "input_tokens": sum(case["input_tokens"] for case in details), "output_tokens": sum(case["output_tokens"] for case in details),
                        "cases": details})
    return {"method": "Synthetic labeled QA; exact expected answer and supporting quote proxy for faithfulness; no LLM judge. Cache disabled.", "variants": results}
