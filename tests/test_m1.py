import json
import unittest

import httpx
from fastapi.testclient import TestClient

from studyvault.config import Settings
from studyvault.main import create_app
from studyvault.ollama import LocalOllama


class M1Tests(unittest.TestCase):
    def client(self, handler, settings=None):
        settings = settings or Settings()
        provider = LocalOllama(settings, httpx.MockTransport(handler))
        return TestClient(create_app(settings, provider), base_url="http://localhost")

    def test_health_is_independent_of_ollama(self):
        def never_called(request):
            self.fail("Health must not call Ollama")
        with self.client(never_called) as c:
            self.assertEqual(c.get("/health").json()["context_length"], 8192)
            self.assertEqual(c.get("/health").json()["status"], "ok")

    def test_generation_and_explicit_context(self):
        def reply(request):
            self.assertEqual(str(request.url), "http://127.0.0.1:11434/api/generate")
            body = json.loads(request.content)
            self.assertEqual(body["model"], "qwen3.5:4b")
            self.assertEqual(body["options"]["num_ctx"], 4096)
            self.assertEqual(body["options"]["num_predict"], 512)
            self.assertEqual(body["options"]["temperature"], 0)
            self.assertFalse(body["stream"])
            self.assertFalse(body["think"])
            return httpx.Response(200, json={"response": "Paging uses frames.", "done": True,
                "prompt_eval_count": 10, "eval_count": 20, "eval_duration": 1_000_000_000,
                "done_reason": "stop"})
        with self.client(reply, Settings(num_ctx=4096)) as c:
            r = c.post("/api/model-test", json={"prompt":"Explain paging", "model":"qwen3.5:4b"})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()["answer"], "Paging uses frames.")
            self.assertEqual(r.json()["generation_tokens_per_second"], 20.0)
            self.assertEqual(r.json()["context_length"], 4096)

    def test_default_model(self):
        def reply(request):
            self.assertEqual(json.loads(request.content)["model"], "qwen3:4b")
            return httpx.Response(200, json={"response":"Hello", "done":True})
        with self.client(reply) as c:
            self.assertEqual(c.post("/api/model-test", json={"prompt":"Hello"}).status_code, 200)

    def test_validation_and_cloud_model_rejected(self):
        def never_called(request):
            self.fail("Invalid requests must not reach Ollama")
        with self.client(never_called) as c:
            for payload in ({"prompt":"  "}, {"prompt":"a"*3001}, {"prompt":"Hi", "model":"qwen3:cloud"}):
                self.assertEqual(c.post("/api/model-test", json=payload).status_code, 422)
        with self.assertRaises(ValueError):
            Settings(model="qwen3:cloud")

    def test_missing_model(self):
        with self.client(lambda req: httpx.Response(404)) as c:
            r = c.post("/api/model-test", json={"prompt":"Hello"})
            self.assertEqual(r.status_code, 503)
            self.assertIn("ollama pull qwen3:4b", r.json()["detail"])

    def test_connection_error(self):
        def fail(req):
            raise httpx.ConnectError("offline", request=req)
        with self.client(fail) as c:
            self.assertEqual(c.post("/api/model-test", json={"prompt":"Hello"}).status_code, 503)

    def test_timeout(self):
        def fail(req):
            raise httpx.ReadTimeout("slow", request=req)
        with self.client(fail) as c:
            self.assertEqual(c.post("/api/model-test", json={"prompt":"Hello"}).status_code, 504)

    def test_malformed_and_incomplete_upstream_response(self):
        for payload in ([], {}, {"response":"", "done":True}, {"response":"partial", "done":False}):
            with self.client(lambda req: httpx.Response(200, json=payload)) as c:
                self.assertEqual(c.post("/api/model-test", json={"prompt":"Hello"}).status_code, 502)

    def test_wrong_host(self):
        with self.client(lambda req: httpx.Response(200)) as c:
            self.assertEqual(c.get("/health", headers={"Host":"evil.example"}).status_code, 400)

    def test_upstream_http_error_no_details_leaked(self):
        with self.client(lambda req: httpx.Response(500, text="internal details")) as c:
            r = c.post("/api/model-test", json={"prompt":"Hello"})
            self.assertEqual(r.status_code, 502)
            self.assertNotIn("internal details", r.text)


if __name__ == "__main__":
    unittest.main()
