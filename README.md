# StudyVault AI — Offline PDF Q&A (M4)

A local-first AI study assistant for your own PDFs. A Python/FastAPI backend extracts page-bounded chunks, stores them with the original PDFs in SQLite, embeds them with local Nomic Embed Text, retrieves exact cosine-similarity matches using NumPy, and generates answers with backend-validated citations using local Qwen. One plain HTML page, no frontend framework or remote assets. This is a tested prototype, not a guarantee of factual correctness.

## Start on Windows

Extract the release in a **new folder**. If upgrading from M2/M3, stop the old server first (Ctrl+C) and copy its `data/` directory into the new project root to retain your SQLite database. Do not copy a running SQLite database or overwrite an existing database containing new work. Back up your data. The schema creates a new embeddings table automatically and preserves M2 documents/chunks. If you do not need old imports, omit the copy and re-upload them. You don't need to redownload installed Ollama models.

From the extracted `studyvault-ai` folder in PowerShell (skip creating the venv if a working one exists in this folder):

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama list
# Only pull missing models:
ollama pull qwen3.5:4b
ollama pull nomic-embed-text
.\.venv\Scripts\python.exe -m studyvault
```

Start Ollama normally first. Open **http://127.0.0.1:8000/** (not `/docs`, which is optional API documentation). Upload a text-based PDF, wait for indexing, select the document and ask a question. Existing documents can be indexed or verified with **Index / verify**. Click a citation to open its original PDF at the physical page, or expand Supporting excerpts to compare text. PDF page navigation depends on the browser's PDF viewer. The web page uses only local assets and backend requests; the Swagger `/docs` assets may require internet.

If a model is missing, start Ollama and pull the named model. If using an older Ollama build that does not support `/api/embed` or structured outputs, update Ollama once before offline use. If answers are rejected due to malformed JSON, try again with a narrower question; the system does not display unvalidated answers. For missing/stale indexes, index the selected documents. After initial dependency and model downloads, the study workflow needs no internet.

## Privacy

The app binds to `127.0.0.1`, does not use system HTTP proxies or cloud fallback, and disallows cross-origin writes. No credentials are needed. Before importing private material, disable Ollama cloud functionality: add `"disable_ollama_cloud": true` to the JSON object in `%USERPROFILE%\.ollama\server.json` (preserve existing settings), then restart Ollama. See https://docs.ollama.com/faq. Local app restrictions do not control Ollama itself, so use its local-only configuration. Only import trusted PDFs; pypdf is not a sandbox for hostile documents. SQLite is local, not encrypted. No logs of prompts are intentionally saved, but OS/app diagnostics may still exist.

## Working with the API

`GET /health` checks API liveness; it does not prove model readiness. The optional `/docs` routes are:

- `POST /api/model-test`: ungrounded smoke test.
- `POST /api/documents`: import PDF; returns `no_text_pages`, one-based physical pages absent from extracted text. Textless PDFs are rejected; mixed PDFs can be partially imported.
- `GET /api/documents`: list imported documents and missing-text page numbers.
- `GET /api/documents/{id}/chunks`: inspect stored text with page, ordinal and chunk ID. `page`, `limit`, `offset` are optional.
- `POST /api/documents/{id}/index`: generate/reuse vectors for current model identity. Upload alone only parses; UI automatically calls this endpoint after upload.
- `POST /api/search`: exact cosine top-k. Body: `{"question":"Explain demand paging", "document_ids":["<actual ID>"],"top_k":5}`.
- `POST /api/ask`: use same body without top_k. Returns cited claims, excerpts and context usage. All five retrieval results may not fit the prompt budget; omitted IDs are reported. Invalid IDs and incomplete model responses are rejected.
- `GET /api/documents/{id}/pdf`: original file (browser can append `#page=5`).

## Evaluation — write your own questions first

Copy `eval/questions_template.json` to `eval/my_questions.json`. Replace the placeholders and supply exactly 20 unique questions: 15 with expected physical PDF page(s), 5 genuinely unanswerable from the selected corpus. Use exact filenames and document IDs from `GET /api/documents`. The earlier `eval/assistant_draft_os_unit3_v1.json` is an example, **not** the user-authored evaluation. Freeze the questions before inspecting results. With the app running, open another terminal in this project:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_retrieval.py eval\my_questions.json
.\.venv\Scripts\python.exe scripts\evaluate_answers.py eval\my_questions.json
```

The first command creates `retrieval-results.json`, reporting top-1 and top-5 page hit rates and all misses with expected and returned pages. A hit matches document ID plus physical page. Multiple acceptable pages are supported. Only the 15 answerable questions count in page-hit rates; the five negatives are not false retrieval misses. The second command runs generation on all questions and writes `answer-evaluation-results.json`, including response status, expected pages, claims, source excerpts and fields for manual correctness/support review. Errors do not count as abstentions. These evaluation output files are ignored by Git. Actual laptop scores have not yet been measured. Editing the algorithm based on these results makes this a development set, not an independent test set.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Automated tests use generated multi-page PDF fixtures, temporary SQLite DBs, and simulated Ollama API responses, including model changes, ranking, invalid citations, output truncation, abstention, and stored PDF access. No models or network are needed for tests. For real-model smoke benchmarking, run `scripts/benchmark_models.py` with both Qwen models installed, then manually inspect the response accuracy and `ollama ps`.

## Key design choices and limitations

- Default `qwen3.5:4b`, provisional after user's live M1 test. M4 reserves 1024 output tokens; M1 smoke retains 512. Configurable `STUDYVAULT_MODEL`, `STUDYVAULT_NUM_CTX` (8192 default, minimum 4096).
- pypdf, page-local 1200-character chunks, up to 150-character overlap; one-based physical PDF pages, not printed slide labels. 25 MiB/500 pages/2M extracted characters. Scanned, encrypted and image-only textless PDFs are unsupported. Mixed text/image-only pages are reported. Real layout/diagram understanding is deferred.
- SQLite `data/studyvault.sqlite3` stores original PDF, chunks and float32 vectors. Use `STUDYVAULT_DB_PATH` to change DB location. Stop app before file-based backup. Vector model name, installed digest, dimensions and prefix version are checked on retrieval. Change `STUDYVAULT_EMBED_MODEL` to an installed approved Nomic tag, then re-index. No index mixing. Truncation is disabled for embeddings; long inputs will explicitly fail instead of clipping.
- Qwen prompt uses whole ranked chunks only, conservative UTF-8 bytes + 768-token template allowance and 1024-token output reserve; `num_ctx` is explicit and reported prompt usage is checked. This is not an exact tokenizer count or proof of the runtime's allocated context. Verify actual context/GPU split with `ollama ps`. Omitted chunks are reported. On malformed, incomplete or fabricated citations the answer is rejected. A valid chunk ID does **not** prove semantic support; check the cited excerpts and page.
- No React, accounts, cloud providers, OCR, image understanding, subject hierarchy, chat history, tools or agents yet. No deletion UI, and no hostile-file sandbox or production authentication. Intended exclusively for a single user on localhost.

Review packets: `docs/review-m1.md`, `docs/review-m2.md`, `docs/review-m3.md`, `docs/review-m4.md`. Initial approved architecture in `docs/plan.md`.
