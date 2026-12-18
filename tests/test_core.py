import unittest
from dataclasses import replace
from unittest.mock import patch
import httpx
import jwt

from app.auth import decode_token, hash_password, issue_token, verify_password
from app.config import Settings
from app.evaluation import run_validation_experiment
from app.model import ModelError, Provider, offline_embedding, vector_text
from app.retrieval import chunk_document, safe_similarity
from app.service import validated_answer


class CoreTests(unittest.TestCase):
    def test_password_and_jwt(self):
        hashed = hash_password("a sufficiently strong password")
        self.assertTrue(verify_password("a sufficiently strong password", hashed))
        self.assertFalse(verify_password("wrong", hashed))
        secret = "secret-for-test-only-" * 3
        token = issue_token({"id":"user","tenant_id":"tenant"},secret)
        self.assertEqual(decode_token(token,secret)["tenant"],"tenant")
        with self.assertRaises(jwt.PyJWTError):
            decode_token(token,"different-secret" * 4)

    def test_chunk_offsets_and_overlap(self):
        source = "The evidence is preserved exactly. " * 100
        compact = chunk_document(source,"compact")
        expanded = chunk_document(source,"expanded")
        self.assertGreater(len(compact),len(expanded))
        self.assertEqual(compact[-1][1],len(source))
        for start,end,content in compact:
            self.assertEqual(content,source[start:end])
        self.assertLess(compact[1][0],compact[0][1])
        disjoint = chunk_document(source,"no-overlap")
        fixed = chunk_document(source,"fixed-boundary")
        self.assertEqual(disjoint[0][1],disjoint[1][0])
        self.assertEqual(fixed[0][1],700)
        self.assertEqual(fixed[1][0],600)

    def test_embedding_provider_can_be_ablated_independently(self):
        settings = Settings("unused", "unused", "unused", "unused", model_mode="gemini", gemini_key="test-only")
        hashed = replace(settings,embedding_mode="offline")
        self.assertEqual(hashed.model_mode,"gemini")
        self.assertEqual(hashed.model_signature,"offline-hash-v1")
        with Provider(hashed) as provider:
            self.assertEqual(provider.embed(["query"]),[offline_embedding("query")])
            self.assertEqual(provider.usage.embedding_calls,0)
        extractive = replace(settings,model_mode="offline",embedding_mode="gemini")
        self.assertEqual(extractive.model_signature,settings.model_signature)

    def test_validation_experiment_measures_real_filtering(self):
        report = run_validation_experiment()
        variants = {variant["id"]:variant for variant in report["variants"]}
        self.assertEqual(report["count"],10)
        self.assertEqual(variants["provenance"]["recall"],1)
        self.assertLess(variants["provenance"]["false_accepts"],variants["structural"]["false_accepts"])
        self.assertEqual(variants["provenance"]["false_accepts"],1)

    def test_embeddings(self):
        vector = offline_embedding("A policy about travel")
        self.assertEqual(len(vector),768)
        self.assertAlmostEqual(sum(x*x for x in vector),1)
        self.assertEqual(vector,offline_embedding("travel policy"))
        self.assertTrue(vector_text(vector).startswith("["))

    def test_citation_validation(self):
        passage = {"id":"chunk","document_id":"document","title":"Policy","content":"The limit is $80 per night.","start_offset":20}
        result = validated_answer([{"chunk_id":"chunk","claim":"$80","quote":"The limit is $80"},{"chunk_id":"other","claim":"unknown","quote":"made up evidence"}], [passage])
        self.assertEqual(len(result["citations"]),1)
        self.assertEqual(result["citations"][0]["start_offset"],20)
        self.assertTrue(validated_answer([{"chunk_id":"chunk","claim":"fake","quote":"false evidence"}],[passage])["abstained"])

    def test_semantic_cache_guards(self):
        self.assertTrue(safe_similarity("what is the domestic lodging limit?", "what is the domestic lodging limit please?"))
        self.assertFalse(safe_similarity("can I claim 80 dollars", "can I claim 90 dollars"))
        self.assertFalse(safe_similarity("can I claim travel", "can I not claim travel"))
        self.assertFalse(safe_similarity("Does A cause B", "Does B cause A"))

    def test_native_gemini_contract(self):
        import json
        settings = Settings("unused", "unused", "unused", "unused", model_mode="gemini", gemini_key="test-only")

        def response(request):
            payload = json.loads(request.content)
            if request.url.path.endswith(":batchEmbedContents"):
                self.assertEqual(payload["requests"][0]["outputDimensionality"], 768)
                self.assertEqual(payload["requests"][0]["taskType"], "RETRIEVAL_QUERY")
                return httpx.Response(200, json={"embeddings":[{"values":[1.0]+[0.0]*767}]})
            self.assertEqual(payload["generationConfig"]["responseMimeType"], "application/json")
            return httpx.Response(200, json={"candidates":[{"content":{"parts":[{"text":json.dumps({"claims":[{"claim":"$80", "chunk_id":"id", "quote":"The limit is $80"}]})}]}}],
                                             "usageMetadata":{"promptTokenCount":12,"candidatesTokenCount":7,"thoughtsTokenCount":3}})

        client = httpx.Client(base_url="https://generativelanguage.googleapis.com/v1beta/", transport=httpx.MockTransport(response))
        with Provider(settings,client) as provider:
            self.assertEqual(len(provider.embed(["query"],query=True)[0]),768)
            self.assertEqual(provider.generate("limit",[],"strict")[0]["claim"],"$80")
            self.assertEqual(provider.usage.input_tokens,12)
            self.assertEqual(provider.usage.output_tokens,10)

    def test_provider_retries_transient_status_and_honors_retry_after(self):
        settings = Settings("unused", "unused", "unused", "unused", model_mode="gemini", gemini_key="test-only")
        responses = iter([httpx.Response(503), httpx.Response(429, headers={"Retry-After":"5"}), httpx.Response(200, json={"ok":True})])
        client = httpx.Client(base_url="https://example.invalid/", transport=httpx.MockTransport(lambda _: next(responses)))
        with Provider(settings,client) as provider, patch("app.model.sleep") as delay:
            self.assertEqual(provider.post("test",{}),{"ok":True})
            self.assertEqual([call.args[0] for call in delay.call_args_list],[1,5])

    def test_provider_does_not_retry_permanent_error_or_long_quota_delay(self):
        settings = Settings("unused", "unused", "unused", "unused", model_mode="gemini", gemini_key="test-only")
        for status, headers in [(401,{}),(429,{"Retry-After":"60"})]:
            with self.subTest(status=status), patch("app.model.sleep") as delay:
                requests = []
                def respond(request):
                    requests.append(request)
                    return httpx.Response(status, headers=headers)
                client = httpx.Client(base_url="https://example.invalid/", transport=httpx.MockTransport(respond))
                with Provider(settings,client) as provider:
                    with self.assertRaisesRegex(ModelError,str(status)):
                        provider.post("test",{})
                self.assertEqual(len(requests),1)
                delay.assert_not_called()
