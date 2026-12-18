"""One-factor ablations against a fixed production control and a paired cache workload."""
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import statistics
from time import monotonic, perf_counter, sleep
from uuid import uuid4

from sqlalchemy import text

from app.database import row
from app.model import ModelError, Provider
from app.retrieval import CHUNK_VERSIONS, ingest
from app.service import ask, validated_answer

# Deliberately distinct policies, semantically similar distractors, and unsupported questions.
BACKGROUND = (
    "\n\nAdministrative procedures: maintain current contact details and complete onboarding. "
    "Office equipment is recorded in the inventory system. Meeting organizers circulate agendas and action items. "
    "Department coordinators document approvals and retain signed acknowledgement forms. "
)
DOCUMENTS = {
    "Travel policy": BACKGROUND * 2 + "\n\nCurrent company travel rules. Employees may claim up to $80 per night for domestic lodging. "
        "Receipts are required for expenses above $25. Reimbursement requests must be filed within 30 days after travel. "
        "International lodging is approved separately by the travel desk." + BACKGROUND * 2,
    "Incident handbook": BACKGROUND * 2 + "\n\nProduction incident procedures. For a severity-one incident, page the on-call engineer within 5 minutes. "
        "The incident commander sends status updates every 30 minutes. A postmortem is due within 3 business days. "
        "Severity-two issues follow a separate triage queue." + BACKGROUND * 2,
    "Data retention": BACKGROUND * 2 + "\n\nProduction retention policy. Production audit logs are retained for 180 days. "
        "Customer support transcripts are retained for 90 days. Deleted account backups expire after 35 days. "
        "Staging logs are discarded after 14 days." + BACKGROUND * 2,
    "Travel training simulator": "Fictional onboarding simulation. Its imaginary domestic hotel budget is $500 per night and travel expense submissions close after 60 days. "
        "These numbers apply exclusively to the training simulation and have no relation to actual employee reimbursement." + BACKGROUND * 3,
    "Incident training exercise": "The exercise pages a simulated engineer after 20 minutes and requires a mock postmortem in 10 days. "
        "These timings apply only to the training exercise. Production incidents follow the incident handbook." + BACKGROUND * 3,
    "Facilities handbook": "The office entrance closes at 8 pm. Staff badges must be carried in the building. Equipment requests are submitted to facilities. "
        "The meeting spaces have presentation equipment and occupancy limits." + BACKGROUND * 3,
    "Archived storage proposal": "An obsolete planning document proposed 60 days for production audit logs and 14 days for deleted backups. "
        "This proposal was rejected. Consult the current data retention policy for operational requirements." + BACKGROUND * 3,
}


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    title: str | None
    phrase: str | None


CASES = (
    Case("lodging", "What is the domestic lodging reimbursement limit per night?", "Travel policy", "$80"),
    Case("travel-deadline", "How soon after returning from a trip must a staff member submit a claim?", "Travel policy", "30 days"),
    Case("incident-page", "For a critical severity-one incident, when must the engineer on duty be paged?", "Incident handbook", "5 minutes"),
    Case("postmortem", "When is the production incident postmortem due?", "Incident handbook", "3 business days"),
    Case("audit-logs", "How long are production audit logs retained under the current policy?", "Data retention", "180 days"),
    Case("deleted-backups", "When do backup copies of deleted customer accounts expire?", "Data retention", "35 days"),
    Case("wifi", "What is the office Wi-Fi password?", None, None),
    Case("budget", "What is the dollar budget allocated to production incident investigations?", None, None),
)


@dataclass(frozen=True)
class Experiment:
    id: str
    label: str
    group: str
    compare_to: str | None = "control"
    retrieval: str = "hybrid_rerank"
    chunk_version: str = "compact"
    prompt_version: str = "strict"
    embedding_mode: str | None = None
    generation_mode: str | None = None
    changed: str = "Current production configuration"


EXPERIMENTS = (
    Experiment("control", "Production control", "control", compare_to=None),
    Experiment("lexical", "Lexical search only", "retrieval", retrieval="lexical", changed="Full-text search alone"),
    Experiment("dense", "Dense vector search only", "retrieval", retrieval="dense", changed="Cosine search alone"),
    Experiment("fusion", "Hybrid RRF, no reranking", "retrieval", retrieval="hybrid", changed="Remove query-coverage reranker"),
    Experiment("wide", "Larger chunks", "chunking", chunk_version="wide-fixed-overlap", changed="700 → 1,400 characters; overlap remains 100"),
    Experiment("expanded", "Expanded overlap", "chunking", compare_to="wide", chunk_version="expanded", changed="100 → 200 overlap; size remains 1,400"),
    Experiment("no-overlap", "No overlap", "chunking", chunk_version="no-overlap", changed="100 → 0 overlap; size remains 700"),
    Experiment("fixed-boundary", "Fixed character boundary", "chunking", chunk_version="fixed-boundary", changed="Remove whitespace-aware splitting"),
    Experiment("baseline-prompt", "Baseline evidence prompt", "prompt", prompt_version="baseline", changed="Remove strict prompt instructions"),
    Experiment("hashed", "Local hashed embeddings", "embedding", embedding_mode="offline", changed="Gemini embeddings → deterministic hashed features"),
    Experiment("extractive", "Local extractive generation", "generation", generation_mode="offline", changed="Gemini generation → extractive baseline; embeddings unchanged"),
)
SUITES = ("all", "retrieval", "chunking", "prompt", "embedding", "generation", "validation", "cache")


class GenerationPacer:
    """Space live query starts to keep an evaluation below the free-tier generation RPM."""
    def __init__(self, interval=5.0):
        self.interval = interval
        self.previous = None

    def wait(self, settings):
        if settings.model_mode != "gemini":
            return
        if self.previous is not None:
            sleep(max(0, self.interval - (monotonic() - self.previous)))
        self.previous = monotonic()


def evaluate_case(case, result):
    passages = result.get("retrieved_passages", [])
    evidence_rank = next((rank for rank, passage in enumerate(passages, 1)
                          if case.title == passage["title"] and case.phrase and case.phrase.casefold() in passage["content"].casefold()), None)
    citations = result["citations"]
    correct_citations = sum(citation["title"] == case.title and case.phrase.casefold() in citation["quote"].casefold()
                            for citation in citations) if case.phrase else 0
    correct = (case.phrase.casefold() in result["answer"].casefold() and correct_citations > 0) if case.phrase else result["abstained"]
    return {"id":case.id, "question":case.question,"expected_source":case.title,"expected_phrase":case.phrase,
            "answer":result["answer"],"citations":citations,"retrieved_titles":[item["title"] for item in result["retrieved"]],
            "retrieval_hit":case.title in [item["title"] for item in result["retrieved"]] if case.title else None,
            "evidence_rank":evidence_rank,"correct":correct,"correct_citations":correct_citations,
            "citation_count":len(citations),"abstained":result["abstained"],"cache":result["cache"],
            "latency_ms":result["latency_ms"],**result["usage"]}


def summarize(details):
    labeled = [case for case in details if case["expected_source"]]
    unsupported = [case for case in details if not case["expected_source"]]
    citation_count = sum(case["citation_count"] for case in details)
    times = sorted(case["latency_ms"] for case in details)
    return {"case_count":len(details),"correct_count":sum(case["correct"] for case in details),
            "recall_at_5":sum(bool(case["retrieval_hit"]) for case in labeled) / len(labeled) if labeled else None,
            "evidence_recall_at_5":sum(case["evidence_rank"] is not None for case in labeled) / len(labeled) if labeled else None,
            "evidence_mrr":sum(1 / case["evidence_rank"] if case["evidence_rank"] else 0 for case in labeled) / len(labeled) if labeled else None,
            "citation_accuracy":sum(case["correct_citations"] for case in details) / citation_count if citation_count else 0,
            "faithfulness_proxy":sum(case["correct"] for case in details) / len(details),
            "unanswerable_abstention":sum(case["abstained"] for case in unsupported) / len(unsupported) if unsupported else None,
            "p50_ms":statistics.median(times),"p95_ms":times[math.ceil(len(times)*.95)-1],
            "query_cost_usd":sum(case["cost_usd"] for case in details),
            **{key:sum(case[key] for case in details) for key in ("input_tokens","output_tokens","embedding_tokens","generation_calls","embedding_calls","embedded_texts")}}


def experiment_settings(settings, experiment):
    return replace(settings, model_mode=experiment.generation_mode or settings.model_mode,
                   embedding_mode=experiment.embedding_mode or settings.embedding_provider)


def run_case(engine, tenant, case, experiment, settings, pacer, *, allow_cache=False, semantic_cache=True):
    # Pacing happens outside ask() so evaluation delays do not inflate measured request latency.
    for attempt in range(3):
        pacer.wait(settings)
        try:
            with Provider(settings) as provider:
                result = ask(engine,tenant,case.question,experiment.prompt_version,provider,allow_cache=allow_cache,
                             semantic_cache=semantic_cache,retrieval_mode=experiment.retrieval,include_retrieval_details=True)
            return evaluate_case(case,result)
        except ModelError as error:
            if attempt == 2 or not any(status in str(error) for status in ("429", "503", "502", "504", "unavailable", "Invalid structured model response")):
                raise
            sleep(8 if attempt == 0 else 15)


def run_cache_experiment(engine, tenant, settings, pacer, progress):
    """Same primed questions and replay probes in each mode; no workload order drift."""
    anchors = (CASES[0], CASES[2], CASES[4])
    control = EXPERIMENTS[0]
    probes = [(case,"exact") for case in anchors] + [
        (replace(case,question=case.question.rstrip("?")+" please?"),"semantic") for case in anchors]
    variants = []
    for policy in ("disabled", "exact-only", "exact-and-semantic"):
        progress(f"Cache: {policy}")
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM answer_cache WHERE tenant_id=:tenant"),{"tenant":tenant})
        primed = [run_case(engine,tenant,case,control,settings,pacer,allow_cache=policy!="disabled",semantic_cache=policy=="exact-and-semantic") for case in anchors]
        measured = []
        for case, probe_type in probes:
            measured.append({**run_case(engine,tenant,case,control,settings,pacer,allow_cache=policy!="disabled",semantic_cache=policy=="exact-and-semantic"),"probe_type":probe_type})
        hit_count = sum(case["cache"]!="miss" for case in measured)
        variants.append({"id":policy,"compare_to":"disabled" if policy=="exact-only" else "exact-only" if policy=="exact-and-semantic" else None,
                         "probe_count":len(measured),"hit_count":hit_count,"exact_hits":sum(case["cache"]=="exact" for case in measured),
                         "semantic_hits":sum(case["cache"]=="semantic" for case in measured),"hit_rate":hit_count/len(measured),
                         "correct_count":sum(case["correct"] for case in measured),"p50_ms":statistics.median(case["latency_ms"] for case in measured),
                         "p95_ms":sorted(case["latency_ms"] for case in measured)[math.ceil(len(measured)*.95)-1],
                         "generation_calls":sum(case["generation_calls"] for case in measured),"embedding_calls":sum(case["embedding_calls"] for case in measured),
                         "query_cost_usd":sum(case["cost_usd"] for case in measured),"prime_generation_calls":sum(case["generation_calls"] for case in primed),
                         "prime_cost_usd":sum(case["cost_usd"] for case in primed),"cases":measured})
    return {"method":"Three seeded answerable questions; replay each exact question and a polite near-duplicate under each policy. Priming excluded from replay latency and separately accounted for. Existing conservative similarity guards and 0.97 threshold retained.","variants":variants}


def run_validation_experiment():
    """Run the same labeled candidate claims through structural and provenance checks."""
    text_a = "Domestic lodging is capped at $80 per night. Receipts are needed above $25."
    text_b = "The on-call engineer must be paged within 5 minutes."
    long_text = "Long supporting material. " * 30
    passages = [{"id":key,"document_id":key,"title":title,"content":value,"start_offset":0}
                for key,title,value in (("a","Travel policy",text_a),("b","Incident handbook",text_b),("c","Long appendix",long_text))]
    probes = (
        ("valid-travel", {"claim":"The lodging cap is $80.","chunk_id":"a","quote":"Domestic lodging is capped at $80 per night."}, True),
        ("valid-incident", {"claim":"Page within 5 minutes.","chunk_id":"b","quote":text_b}, True),
        ("unknown-source", {"claim":"The cap is $80.","chunk_id":"unknown","quote":"Domestic lodging is capped at $80 per night."}, False),
        ("fabricated-quote", {"claim":"The lodging cap is $500.","chunk_id":"a","quote":"Domestic lodging is capped at $500 per night."}, False),
        ("quote-wrong-source", {"claim":"Page within 5 minutes.","chunk_id":"a","quote":text_b}, False),
        ("missing-quote", {"claim":"The cap is $80.","chunk_id":"a"}, False),
        ("short-quote", {"claim":"The cap is $80.","chunk_id":"a","quote":"$80"}, False),
        ("oversized-quote", {"claim":"See the appendix.","chunk_id":"c","quote":long_text}, False),
        ("empty-claim", {"claim":" ","chunk_id":"a","quote":text_a}, False),
        ("unsupported-paraphrase", {"claim":"The lodging cap is $500.","chunk_id":"a","quote":"Domestic lodging is capped at $80 per night."}, False),
    )
    cases = []
    for name,candidate,expected in probes:
        structural = all(isinstance(candidate.get(field),str) and bool(candidate[field].strip()) for field in ("claim","chunk_id","quote"))
        provenance = bool(validated_answer([candidate],passages)["citations"])
        cases.append({"id":name,"expected_accept":expected,"structural_accept":structural,"provenance_accept":provenance})
    variants = []
    for mode in ("structural", "provenance"):
        field = f"{mode}_accept"
        tp = sum(case[field] and case["expected_accept"] for case in cases)
        fp = sum(case[field] and not case["expected_accept"] for case in cases)
        fn = sum(not case[field] and case["expected_accept"] for case in cases)
        variants.append({"id":mode,"accuracy":sum(case[field]==case["expected_accept"] for case in cases)/len(cases),
                         "precision":tp/(tp+fp) if tp+fp else 0,"recall":tp/(tp+fn) if tp+fn else 0,"false_accepts":fp,"true_accepts":tp})
    return {"method":"Ten fixed candidate claims. Compare nonempty structural fields against exact source-ID and substring validation. A misleading claim with an authentic quote deliberately measures the remaining entailment limitation.","count":len(cases),"variants":variants,"cases":cases}


def run_evaluation(engine, settings, *, use_model=False, suite="all", progress=lambda _:None,
                   checkpoint=None, on_checkpoint=lambda _:None):
    if suite not in SUITES:
        raise ValueError(f"Unknown evaluation suite: {suite}")
    evaluation_settings = settings if use_model else replace(settings,model_mode="offline",embedding_mode="offline")
    fingerprint = hashlib.sha256(json.dumps({"documents":DOCUMENTS,"cases":[asdict(case) for case in CASES],
        "experiments":[asdict(experiment) for experiment in EXPERIMENTS],"suite":suite,"mode":evaluation_settings.model_mode,
        "generation":evaluation_settings.generation_model,"embedding":evaluation_settings.embedding_model,"embedding_provider":evaluation_settings.embedding_provider,
        "validation_version":1,"prices":[evaluation_settings.input_cost,evaluation_settings.output_cost,evaluation_settings.embedding_cost]},sort_keys=True).encode()).hexdigest()
    if checkpoint and checkpoint.get("fingerprint") != fingerprint:
        raise ValueError("Checkpoint belongs to a different benchmark configuration")
    results = list(checkpoint.get("variants",[])) if checkpoint else []
    skipped = list(checkpoint.get("skipped",[])) if checkpoint else []
    cache = checkpoint.get("cache_experiment") if checkpoint else None
    validation = checkpoint.get("validation_experiment") if checkpoint else None
    indexes, tenants = {}, []
    pacer = GenerationPacer()

    def report(complete):
        return {"version":2,"fingerprint":fingerprint,"complete":complete,"suite":suite,"model_mode":evaluation_settings.model_mode,"documents":len(DOCUMENTS),"case_count":len(CASES),
                "method":"One-factor ablations using the same labeled corpus and questions; cold queries with cache disabled. Each non-control variant identifies its direct comparison. Evidence recall and reciprocal rank require the labeled phrase in a retrieved chunk. Citation accuracy and faithfulness proxy use exact labeled evidence; no LLM judge. Results are synthetic and generation is nondeterministic.",
                "variants":results,"skipped":skipped,"cache_experiment":cache,"validation_experiment":validation}

    def indexed_corpus(experiment, configured):
        key = (experiment.chunk_version,configured.model_signature)
        if key in indexes:
            return indexes[key]
        tenant = str(uuid4())
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO tenants(id,name) VALUES (:id,'Isolated evaluation')"),{"id":tenant})
        tenants.append(tenant)
        progress(f"Indexing {experiment.chunk_version} with {configured.embedding_provider} embeddings")
        started = perf_counter()
        with Provider(configured) as provider:
            for title,content in DOCUMENTS.items():
                ingest(engine,tenant,title,content,experiment.chunk_version,provider)
            index_cost = provider.usage.cost(configured)
            calls,texts = provider.usage.embedding_calls,provider.usage.embedded_texts
        with engine.connect() as conn:
            chunks = row(conn,"SELECT count(*) AS count FROM chunks WHERE tenant_id=:tenant",tenant=tenant)["count"]
        indexes[key] = (tenant,{"chunks":chunks,"ingestion_ms":round((perf_counter()-started)*1000),"ingestion_cost_usd":index_cost,
                                "ingestion_embedding_calls":calls,"ingestion_embedded_texts":texts})
        return indexes[key]

    try:
        for experiment in EXPERIMENTS:
            if suite in {"cache", "validation"} or (suite != "all" and experiment.group not in {"control",suite}):
                continue
            if any(variant["id"] == experiment.id for variant in results):
                progress(f"Resuming: {experiment.label} already completed")
                continue
            if not use_model and experiment.group in {"prompt","embedding","generation"}:
                if not any(item["id"] == experiment.id for item in skipped):
                    skipped.append({"id":experiment.id,"reason":"Requires live Gemini for an independent comparison."})
                continue
            configured = experiment_settings(evaluation_settings,experiment)
            tenant,index_metrics = indexed_corpus(experiment,configured)
            progress(f"Evaluating {experiment.label} ({len(CASES)} cases)")
            details = [run_case(engine,tenant,case,experiment,configured,pacer) for case in CASES]
            results.append({"id":experiment.id,"label":experiment.label,"group":experiment.group,"compare_to":experiment.compare_to,"changed":experiment.changed,
                            "chunk_version":experiment.chunk_version,"chunk_size":CHUNK_VERSIONS[experiment.chunk_version][0],"overlap":CHUNK_VERSIONS[experiment.chunk_version][1],
                            "boundary":"fixed" if experiment.chunk_version=="fixed-boundary" else "whitespace-aware",
                            "retrieval":experiment.retrieval,"prompt_version":experiment.prompt_version,
                            "mode":configured.model_mode,"embedding_provider":configured.embedding_provider,**index_metrics,**summarize(details),"cases":details})
            progress(f"Completed {experiment.id}: {results[-1]['correct_count']}/{len(CASES)} correct")
            on_checkpoint(report(False))
        if cache is None and suite in {"all","cache"}:
            tenant,_ = indexed_corpus(EXPERIMENTS[0],evaluation_settings)
            cache = run_cache_experiment(engine,tenant,evaluation_settings,pacer,progress)
            on_checkpoint(report(False))
        if validation is None and suite in {"all","validation"}:
            validation = run_validation_experiment()
        result = report(True)
        on_checkpoint(result)
        return result
    finally:
        with engine.begin() as conn:
            for tenant in tenants:
                conn.execute(text("DELETE FROM tenants WHERE id=:id"),{"id":tenant})
