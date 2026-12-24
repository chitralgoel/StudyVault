# Review Packet — M1

**Built:** A minimal FastAPI service with `/health` (app liveness) and `/api/model-test` (ungrounded Ollama smoke test), request validation, local-only model allowlist and structured error handling. Ten mocked API tests passed; a real HTTP launch returned 200 for health and the expected 503 with Ollama absent. A benchmark script compares Qwen3 4B and Qwen3.5 4B on identical prompts after warmup.

**Decisions:** Fixed loopback endpoint, HTTPX without proxies or redirects; no keys or cloud fallback. Native Ollama generation instead of framework overhead. Explicit `num_ctx=8192` (configurable), 512 generation tokens, deterministic temperature, thinking disabled for comparable smoke runs. Real PDF work will use pypdf rather than PyMuPDF. Plain HTML deferred to M4. No database yet.

**Open doubts:** Actual generation, latency, CPU/GPU offload and quality require a run on the Lenovo. Confirm both tags accept these settings and disable Ollama cloud mode. A requested context size does not prove inputs fit; M4 must budget tokens and handle overflow. Smoke benchmarks are not RAG evaluation.

**Next:** Verify live M1, choose a provisional model, then implement page-bounded PDF ingestion. Freeze 20-question real-PDF test set before M3.

**Code needing review:** `studyvault/config.py`, `studyvault/ollama.py`, `studyvault/main.py`, `tests/test_m1.py`, `scripts/benchmark_models.py`. No other code is required for this review.
