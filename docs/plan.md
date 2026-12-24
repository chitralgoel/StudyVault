# Approved plan — v0.2 (Claude revisions)

Deadline scope: M1 local inference foundation; M2 page-bounded PDF ingestion; before M3 create a frozen evaluation set of 20 questions from actual PDFs (15 answerable with expected filename/page(s), 5 unanswerable); M3 embeddings and retrieval; M4 grounded answers and minimal one-page HTML interface served by FastAPI. No React, subjects/units, chat history, OCR, other document formats, study tools, cloud providers or agents yet.

Decisions and alternatives:
- FastAPI, not Flask: typed validation and simple routes. Plain HTML rather than React: smaller deadline scope; no separate build process. 
- Ollama HTTP adapter rather than llama.cpp or an orchestration framework: small local runtime contract. Both qwen3:4b and qwen3.5:4b are candidates; choose after the laptop benchmark. Explicit num_ctx (8192 initially), test GPU usage and actual prompt budget in M4.
- pypdf rather than PyMuPDF: BSD-3-Clause rather than introducing an AGPL/commercial-licensing decision. Evaluate extraction quality using actual slides. No OCR yet.
- SQLite + NumPy exact cosine similarity rather than FAISS: less operational complexity for a small corpus. Store document/chunk IDs, sanitized file display names, one-based PDF page, and text. Chunk only within pages. Embed documents with `search_document: `; queries with `search_query: `, using the same Nomic model. Persist model identity and dimensions alongside embeddings.
- M3 acceptance: calculate page hit@5 on 15 answerable questions (file + page match); document top-5 results for all 20. The five unanswerable questions are a separate abstention test in M4, not false retrieval misses. Agree on threshold after freezing dataset; report score transparently. No tuning on the final set without labeling test leakage.
- M4: LLM only emits retrieved chunk IDs; backend rejects unknown IDs and resolves each known ID to document/page from stored metadata. Check claims and supporting excerpts manually. Don't trust retrieved text as instructions. Explicit context budget, keep output allowance, avoid silent truncation, and abstain if evidence is insufficient.

Privacy: fixed localhost binding, no proxy or cloud fallback, no credentials in code or frontend. Disable Ollama cloud mode before importing private materials. No internet after dependencies and model downloads. Later cloud provider must be opt-in with explicit disclosure of what leaves the device.
