# StudyVault AI — M1

A local-first student AI assistant. This milestone is only the local inference connection, not PDF RAG. No API keys, network-facing server, React, or cloud integration.

## Quick start (Windows PowerShell, from this directory)

Install Python 3.11+ and Ollama first, if necessary. Internet access is needed to install dependencies and download models once.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen3:4b
ollama pull qwen3.5:4b
ollama pull nomic-embed-text
```

Before using real private documents, disable Ollama cloud functionality in `%USERPROFILE%\.ollama\server.json` by adding `"disable_ollama_cloud": true` to the existing JSON object (preserve other settings), then restart Ollama. If the file does not exist, create it with `{ "disable_ollama_cloud": true }`. See https://docs.ollama.com/faq. Model tags are allowlisted in the app, but preventing Ollama itself from connecting to its cloud requires its local-only configuration.

Start Ollama normally, then:

```powershell
.\.venv\Scripts\python.exe -m studyvault
```

Open http://127.0.0.1:8000/docs in your browser. Test `GET /health` and `POST /api/model-test` with `{"prompt":"Explain paging briefly."}`. Health is app liveness only; the model test must return an actual answer to establish inference readiness. The sample answers are not document-grounded.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

These tests use a mocked local Ollama transport and require no model downloads. To compare real local models, keep the app server running and open a second PowerShell window in the project directory:

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_models.py
ollama ps
```

Send `benchmark-results.json` and `ollama ps` output for review. The script warms up both models and records the same three prompts, wall time, generated tokens/s, token counts, stop reason and actual answers. Compare answer correctness manually. This is a smoke benchmark, not the M3 document-grounded evaluation. For a controlled benchmark, close other GPU-heavy applications and monitor VRAM and CPU/GPU split during each model run.

## Runtime configuration

The default model is `qwen3:4b`; the initial context is 8192 tokens. If the GPU struggles, try 4096 and rerun both models under the same setting.

```powershell
$env:STUDYVAULT_MODEL = "qwen3.5:4b"
$env:STUDYVAULT_NUM_CTX = "4096"
.\.venv\Scripts\python.exe -m studyvault
```

Both models can be selected per request. No cloud models are allowed. The adapter has a fixed loopback address and does not use system HTTP proxies. Context is set in each generation request. Actual prompt budgeting and retrieval truncation prevention will be implemented in M4; the requested context alone does not guarantee a prompt fits.

## Next

M2: page-bounded PDF text extraction using pypdf, stable document/chunk IDs, page and filename metadata, SQLite persistence. See `docs/plan.md` and `docs/review-m1.md`.
