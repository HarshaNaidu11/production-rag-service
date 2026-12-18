"""Run against the Compose PostgreSQL and Redis services using an isolated tenant pair."""
from dataclasses import replace
import os
import secrets
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import text

from app.config import Settings
from app.database import engine_for
from app.main import create_app


@unittest.skipUnless(os.getenv("RUN_INTEGRATION") == "1", "requires Compose datastore")
class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = replace(Settings.from_env(), model_mode="offline", rate_limit=1000)
        cls.engine = engine_for(cls.settings.database_url)
        cls.client = TestClient(create_app(cls.settings))
        cls.tenants = []
        cls.password = secrets.token_urlsafe(24)

    @classmethod
    def tearDownClass(cls):
        with cls.engine.begin() as conn:
            for tenant in cls.tenants:
                conn.execute(text("DELETE FROM tenants WHERE id=:tenant"),{"tenant":tenant})
        cls.client.close()
        cls.engine.dispose()

    def register(self):
        email = f"{uuid4()}@test.invalid"
        response = self.client.post("/api/auth/register",json={"email":email,"password":self.password,"tenant_name":"Integration test","bootstrap_token":self.settings.bootstrap_token})
        self.assertEqual(response.status_code,201,response.text)
        headers = {"Authorization":"Bearer "+response.json()["access_token"]}
        tenant = self.client.get("/api/me",headers=headers).json()["tenant_id"]
        self.tenants.append(tenant)
        return headers, email

    def test_end_to_end_isolation_rbac_cache_and_evaluation(self):
        self.assertEqual(self.client.get("/health").status_code,200)
        self.assertEqual(self.client.get("/api/documents").status_code,401)
        a,email = self.register()
        b,_ = self.register()
        login = self.client.post("/api/auth/login",json={"email":email,"password":self.password})
        self.assertEqual(login.status_code,200)
        document = {"title":"Travel Policy","content":"The domestic lodging limit is $80 per night. Receipts are required for lodging expenses.","chunk_version":"compact"}
        first = self.client.post("/api/documents",json=document,headers=a)
        self.assertEqual(first.status_code,201,first.text)
        doc_id = first.json()["id"]
        self.assertFalse(self.client.post("/api/documents",json=document,headers=a).json()["created"])
        self.assertEqual(self.client.get("/api/documents",headers=b).json(),[])
        other = self.client.delete(f"/api/documents/{doc_id}",headers=b)
        self.assertEqual(other.status_code,404)
        query = {"question":"What is the domestic lodging limit per night?","prompt_version":"strict"}
        answer = self.client.post("/api/query",json=query,headers=a)
        self.assertEqual(answer.status_code,200,answer.text)
        self.assertIn("$80",answer.json()["answer"])
        self.assertEqual(answer.json()["citations"][0]["document_id"],doc_id)
        self.assertEqual(answer.json()["cache"],"miss")
        self.assertEqual(self.client.post("/api/query",json=query,headers=a).json()["cache"],"exact")
        semantic = self.client.post("/api/query",json={"question":query["question"].rstrip("?")+" please?"},headers=a).json()
        self.assertEqual(semantic["cache"],"semantic",semantic)
        other = self.client.post("/api/query",json=query,headers=b).json()
        self.assertTrue(other["abstained"])
        self.assertEqual(other["citations"],[])
        reader_email = f"{uuid4()}@test.invalid"
        self.assertEqual(self.client.post("/api/members",json={"email":reader_email,"password":self.password,"role":"reader"},headers=a).status_code,201)
        token = self.client.post("/api/auth/login",json={"email":reader_email,"password":self.password}).json()["access_token"]
        reader = {"Authorization":"Bearer "+token}
        self.assertEqual(self.client.post("/api/documents",json=document,headers=reader).status_code,403)
        self.assertEqual(self.client.post("/api/evaluations",json={},headers=reader).status_code,403)
        self.assertIn("$80",self.client.post("/api/query",json=query,headers=reader).json()["answer"])
        self.assertEqual(self.client.delete(f"/api/documents/{doc_id}",headers=a).status_code,204)
        self.assertTrue(self.client.post("/api/query",json=query,headers=a).json()["abstained"])
        self.assertGreaterEqual(self.client.get("/api/stats",headers=a).json()["cache_hits"],2)
        evaluation = self.client.post("/api/evaluations",json={"use_model":False},headers=a)
        self.assertEqual(evaluation.status_code,201,evaluation.text)
        self.assertEqual(len(evaluation.json()["variants"]),2)
        self.assertEqual(len(self.client.get("/api/evaluations",headers=a).json()),1)
        self.assertEqual(self.client.get("/api/evaluations",headers=b).json(),[])
        self.assertIn("rag_queries_total",self.client.get("/metrics").text)

    def test_rate_limit(self):
        limited = TestClient(create_app(replace(self.settings,rate_limit=1)))
        headers,_ = self.register()
        # Register helper already used the tenant's first rate-limit slot.
        self.assertEqual(limited.get("/api/me",headers=headers).status_code,429)
        limited.close()
