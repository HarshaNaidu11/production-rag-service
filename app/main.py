import hmac
import json
import logging
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import UUID, uuid4

import jwt
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field, field_validator
from redis import Redis
from redis.exceptions import RedisError
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app.auth import decode_token, hash_password, issue_token, verify_password
from app.config import Settings
from app.database import engine_for, row, rows
from app.evaluation import run_evaluation
from app.model import ModelError, Provider
from app.retrieval import delete_document, ingest
from app.service import ask

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("rag")
REQUESTS = Counter("rag_http_requests", "HTTP requests by route and status", ["route", "status"])
HTTP_LATENCY = Histogram("rag_http_seconds", "HTTP request latency by route", ["route"], buckets=(.01,.05,.1,.25,.5,1,2,5,10,30,90))
TOKEN = HTTPBearer(auto_error=False)


class BodyLimit:
    def __init__(self, app, maximum=500_000):
        self.app, self.maximum = app, maximum

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in {"POST", "PUT", "PATCH"}:
            return await self.app(scope, receive, send)
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body.extend(message.get("body", b""))
            if len(body) > self.maximum:
                return await JSONResponse({"detail":"Request body exceeds limit"}, status_code=413)(scope, receive, send)
            if not message.get("more_body", False):
                break
        delivered = False

        async def replay():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type":"http.request", "body":bytes(body), "more_body":False}

        return await self.app(scope, replay, send)


class Credentials(BaseModel):
    email: str = Field(min_length=3, max_length=254, pattern=r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
    password: str = Field(min_length=12, max_length=128)

    @field_validator("email")
    @classmethod
    def normalize_email(cls, value):
        return value.casefold()


class Register(Credentials):
    tenant_name: str = Field(min_length=2, max_length=100)
    bootstrap_token: str = Field(min_length=1, max_length=200)


class Member(Credentials):
    role: Literal["admin", "reader"] = "reader"


class Document(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=10, max_length=50000)
    chunk_version: Literal["compact", "expanded"] = "compact"

    @field_validator("title", "content")
    @classmethod
    def reject_blank(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("Cannot be blank")
        return value


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    prompt_version: Literal["baseline", "strict"] = "strict"

    @field_validator("question")
    @classmethod
    def strip_question(cls, value):
        value = value.strip()
        if len(value) < 3:
            raise ValueError("Question is too short")
        return value


class EvaluationRequest(BaseModel):
    use_model: bool = False
    suite: Literal["all", "retrieval", "chunking", "prompt", "embedding", "generation", "validation", "cache"] = "all"


def create_app(settings=None):
    settings = settings or Settings.from_env()
    engine = engine_for(settings.database_url)
    redis = Redis.from_url(settings.redis_url, socket_connect_timeout=2, socket_timeout=2)
    app = FastAPI(title="Production RAG Service", version="1.0.0")
    app.add_middleware(BodyLimit)
    dummy_hash = hash_password("unregistered user verification placeholder")

    def limit(key, maximum):
        try:
            count = redis.eval("local n=redis.call('INCR',KEYS[1]); if n==1 then redis.call('EXPIRE',KEYS[1],60) end; return n", 1, f"rag:rate:{key}")
        except RedisError:
            raise HTTPException(503, "Rate limiter unavailable") from None
        if count > maximum:
            raise HTTPException(429, "Rate limit exceeded", headers={"Retry-After": "60"})

    def anonymous(request: Request):
        limit(f"auth:{request.client.host if request.client else 'unknown'}", 15)

    def principal(credentials: HTTPAuthorizationCredentials | None = Depends(TOKEN)):
        if credentials is None:
            raise HTTPException(401, "Authentication required", headers={"WWW-Authenticate": "Bearer"})
        try:
            claims = decode_token(credentials.credentials, settings.jwt_secret)
            user_id, tenant_id = str(UUID(claims["sub"])), str(UUID(claims["tenant"]))
        except (jwt.PyJWTError, ValueError, TypeError, KeyError):
            raise HTTPException(401, "Invalid or expired token", headers={"WWW-Authenticate": "Bearer"}) from None
        with engine.connect() as conn:
            user = row(conn, "SELECT id::text,tenant_id::text,email,role FROM users WHERE id=:id AND tenant_id=:tenant", id=user_id, tenant=tenant_id)
        if user is None:
            raise HTTPException(401, "User unavailable")
        limit(f"tenant:{tenant_id}", settings.rate_limit)
        return dict(user)

    def admin(user=Depends(principal)):
        if user["role"] != "admin":
            raise HTTPException(403, "Admin role required")
        return user

    @app.middleware("http")
    async def observe(request, call_next):
        started = perf_counter()
        status = 500
        try:
            content_length = request.headers.get("content-length")
            if content_length and (not content_length.isdigit() or int(content_length) > 500_000):
                result = JSONResponse({"detail": "Request body exceeds limit"}, status_code=413)
            else:
                result = await call_next(request)
            status = result.status_code
            result.headers["X-Content-Type-Options"] = "nosniff"
            result.headers["Referrer-Policy"] = "no-referrer"
            result.headers["Cache-Control"] = "no-store"
            return result
        finally:
            route = getattr(request.scope.get("route"), "path", "unmatched")
            elapsed = perf_counter() - started
            REQUESTS.labels(route, str(status)).inc()
            HTTP_LATENCY.labels(route).observe(elapsed)
            logger.info(json.dumps({"event": "http_request", "method": request.method, "route": route, "status": status, "duration_ms": round(elapsed*1000)}))

    @app.exception_handler(ModelError)
    async def model_error(_request, error):
        return JSONResponse({"detail": str(error)}, status_code=502)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request, error):
        return JSONResponse({"detail":[{"loc":item["loc"],"msg":item["msg"],"type":item["type"]} for item in error.errors()]},status_code=422)

    @app.get("/health")
    def health():
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            redis.ping()
        except Exception:
            raise HTTPException(503, "Database or Redis unavailable") from None
        return {"status": "ok", "mode": settings.model_mode}

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard():
        return Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")

    @app.post("/api/auth/register", status_code=201, dependencies=[Depends(anonymous)])
    def register(payload: Register):
        if not hmac.compare_digest(payload.bootstrap_token.encode(), settings.bootstrap_token.encode()):
            raise HTTPException(403, "Invalid registration token")
        tenant, user = str(uuid4()), str(uuid4())
        try:
            with engine.begin() as conn:
                conn.execute(text("INSERT INTO tenants(id,name) VALUES (:id,:name)"), {"id": tenant,"name": payload.tenant_name.strip()})
                conn.execute(text("INSERT INTO users(id,tenant_id,email,password_hash,role) VALUES (:id,:tenant,:email,:hash,'admin')"),
                             {"id": user,"tenant": tenant,"email": payload.email,"hash": hash_password(payload.password)})
        except IntegrityError:
            raise HTTPException(409, "Email already registered") from None
        return {"access_token": issue_token({"id": user,"tenant_id": tenant},settings.jwt_secret),"token_type":"bearer","role":"admin"}

    @app.post("/api/auth/login", dependencies=[Depends(anonymous)])
    def login(payload: Credentials):
        with engine.connect() as conn:
            user = row(conn, "SELECT * FROM users WHERE email=:email", email=payload.email)
        verified = verify_password(payload.password, user["password_hash"] if user else dummy_hash)
        if user is None or not verified:
            raise HTTPException(401, "Invalid credentials")
        return {"access_token": issue_token(user, settings.jwt_secret), "token_type":"bearer", "role":user["role"]}

    @app.get("/api/me")
    def me(user=Depends(principal)):
        with engine.connect() as conn:
            tenant = row(conn, "SELECT name,revision FROM tenants WHERE id=:id", id=user["tenant_id"])
        return {**user, "tenant_name":tenant["name"], "revision":tenant["revision"], "model_mode":settings.model_mode}

    @app.post("/api/members", status_code=201)
    def add_member(payload: Member, user=Depends(admin)):
        try:
            with engine.begin() as conn:
                conn.execute(text("INSERT INTO users(id,tenant_id,email,password_hash,role) VALUES (:id,:tenant,:email,:hash,:role)"),
                             {"id":str(uuid4()),"tenant":user["tenant_id"],"email":payload.email,"hash":hash_password(payload.password),"role":payload.role})
        except IntegrityError:
            raise HTTPException(409, "Email already registered") from None
        return {"email":payload.email,"role":payload.role}

    @app.get("/api/documents")
    def documents(user=Depends(principal)):
        with engine.connect() as conn:
            return [dict(value) for value in rows(conn, """SELECT d.id::text,d.title,d.chunk_version,d.embedding_model,d.created_at,count(c.id) AS chunks
                FROM documents d LEFT JOIN chunks c ON c.document_id=d.id AND c.tenant_id=d.tenant_id WHERE d.tenant_id=:tenant
                GROUP BY d.id ORDER BY d.created_at DESC LIMIT 200""", tenant=user["tenant_id"])]

    @app.post("/api/documents", status_code=201)
    def upload(payload: Document, user=Depends(admin)):
        limit(f"ingest:{user['tenant_id']}", 10)
        with Provider(settings) as provider:
            document, created = ingest(engine, user["tenant_id"], payload.title,payload.content,payload.chunk_version,provider)
        return {"id":document,"created":created}

    @app.delete("/api/documents/{document_id}", status_code=204)
    def remove(document_id: UUID, user=Depends(admin)):
        if not delete_document(engine,user["tenant_id"],str(document_id)):
            raise HTTPException(404,"Document not found")
        return Response(status_code=204)

    @app.post("/api/query")
    def query(payload: Question, user=Depends(principal)):
        limit(f"query:{user['tenant_id']}", 30)
        with Provider(settings) as provider:
            return ask(engine,user["tenant_id"],payload.question,payload.prompt_version,provider)

    @app.get("/api/stats")
    def stats(user=Depends(principal)):
        with engine.connect() as conn:
            result = row(conn,"""SELECT count(*) AS queries,count(*) FILTER(WHERE cache_status!='miss') AS cache_hits,
                COALESCE(round(percentile_cont(.95) WITHIN GROUP(ORDER BY latency_ms)::numeric,1),0) AS p95_ms,
                coalesce(sum(cost_usd),0) AS cost_usd,coalesce(sum(input_tokens+output_tokens+embedding_tokens),0) AS tokens,
                count(*) FILTER(WHERE abstained) AS abstentions FROM query_runs WHERE tenant_id=:tenant""",tenant=user["tenant_id"])
            counts = row(conn,"SELECT count(*) AS document_count FROM documents WHERE tenant_id=:tenant",tenant=user["tenant_id"])
            recent = list(rows(conn,"SELECT created_at,cache_status,latency_ms,input_tokens,output_tokens,cost_usd,citations,abstained FROM query_runs WHERE tenant_id=:tenant ORDER BY created_at DESC LIMIT 30",tenant=user["tenant_id"]))
        return {**dict(result),**dict(counts),"recent":[dict(value) for value in recent]}

    @app.post("/api/evaluations", status_code=201)
    def evaluate(payload: EvaluationRequest, user=Depends(admin)):
        if payload.use_model and settings.model_mode != "gemini":
            raise HTTPException(400,"Configure Gemini before running a model evaluation")
        limit(f"evaluation:{user['tenant_id']}", 2)
        report = run_evaluation(engine,settings,use_model=payload.use_model,suite=payload.suite)
        evaluation = str(uuid4())
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO evaluations(id,tenant_id,report) VALUES (:id,:tenant,CAST(:report AS jsonb))"), {"id":evaluation,"tenant":user["tenant_id"],"report":json.dumps(report)})
        return {"id":evaluation,**report}

    @app.get("/api/evaluations")
    def evaluations(user=Depends(admin)):
        with engine.connect() as conn:
            return [{"id":value["id"],"created_at":value["created_at"],**value["report"]} for value in rows(conn,"SELECT id::text,created_at,report FROM evaluations WHERE tenant_id=:tenant ORDER BY created_at DESC LIMIT 10",tenant=user["tenant_id"])]

    @app.get("/api/evaluations/reference")
    def reference_evaluations(user=Depends(admin)):
        # Only synthetic reports shipped with the source tree are exposed here.
        directory = Path(__file__).with_name("benchmarks")
        reports = []
        for mode in ("gemini", "offline"):
            path = directory / f"ablation-{mode}.json"
            if path.is_file():
                reports.append({"id":f"reference-{mode}","reference":True,**json.loads(path.read_text(encoding="utf-8"))})
        return reports

    return app
