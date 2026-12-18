"""Exercise the running HTTP deployment with an isolated synthetic tenant."""
import json
import secrets
from uuid import uuid4

import httpx
from sqlalchemy import text

from app.config import Settings
from app.database import engine_for


def main():
    settings = Settings.from_env()
    engine = engine_for(settings.database_url)
    tenant = None
    with httpx.Client(base_url="http://localhost:8000", timeout=90) as client:
        try:
            health = client.get("/health").json()
            auth = client.post("/api/auth/register", json={"email":f"{uuid4()}@smoke.invalid","password":secrets.token_urlsafe(24),
                               "tenant_name":"HTTP smoke test","bootstrap_token":settings.bootstrap_token})
            auth.raise_for_status()
            client.headers["Authorization"] = "Bearer " + auth.json()["access_token"]
            tenant = client.get("/api/me").json()["tenant_id"]
            upload = client.post("/api/documents", json={"title":"Synthetic travel policy", "content":"Domestic lodging reimbursement is capped at $80 per night. Submit the original receipt within 30 days.","chunk_version":"compact"})
            upload.raise_for_status()
            payload = {"question":"What is the domestic lodging reimbursement cap per night?","prompt_version":"strict"}
            first = client.post("/api/query",json=payload)
            first.raise_for_status()
            second = client.post("/api/query",json=payload)
            second.raise_for_status()
            fresh,cached = first.json(),second.json()
            assert "$80" in fresh["answer"] and fresh["citations"] and cached["cache"] == "exact", (fresh,cached)
            assert fresh["citations"] == cached["citations"] and cached["usage"]["input_tokens"] == 0
            print(json.dumps({"status":"passed","mode":health["mode"],"answer":fresh["answer"],"citation":fresh["citations"][0]["quote"],
                              "fresh_latency_ms":fresh["latency_ms"],"cached_latency_ms":cached["latency_ms"],"usage":fresh["usage"],"cache":cached["cache"]},indent=2))
        finally:
            if tenant:
                with engine.begin() as conn:
                    conn.execute(text("DELETE FROM tenants WHERE id=:tenant"),{"tenant":tenant})
            engine.dispose()


if __name__ == "__main__":
    main()
