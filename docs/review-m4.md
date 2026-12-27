# Review Packet — M4

**Built:** `POST /api/ask` retrieves five chunks, budgets complete sources, requests structured Qwen claims, validates chunk IDs against only prompt-included sources, and resolves citations to physical pages and excerpts. Abstention is supported; invalid, contradictory and truncated responses are rejected. A one-page local HTML interface uploads/indexes, selects files, asks questions, expands excerpts, and opens original PDF pages. Optional answer-evaluation runner records manual review fields and abstention counts. 39 cumulative automated tests passed (8 new M4). Live HTTP smoke and both synthetic 20-question report runs passed with simulated Ollama; JavaScript syntax checked. No actual Ollama inference here.

**Decisions:** Structured JSON claims instead of free-text citation parsing; no outside knowledge instruction or similarity cutoff; require evidence and explicit abstention. Reserve 1024 output tokens plus 768 template allowance, use conservative UTF-8 byte budget and explicit reported token checks rather than exact tokenizer dependency. Whole chunks are included or reported omitted. Serve original PDF from SQLite with page fragment, not reconstructed pages. Plain HTML/CSS/JS, same-origin requests, hashed inline assets, no CDN or cloud keys.

**Open doubts:** Real model adherence/answer support, exact runtime context allocation, retrieval hit rates and GPU behavior remain unverified. Valid citation IDs don't prove factual support; review claims manually. User-authored question set pending. Browser visual test couldn't launch because the Chromium binary is absent in the build environment; test on Lenovo. PDF page navigation depends on viewer support.

**Next:** Run the user-authored evaluation, inspect all misses, review evidence and refusals; tune on a development set and keep a separate held-out test set. No extra study features until core quality is measured.

**Review code:** `rag.py`, `ollama.py` generation options, M4 routes in `main.py`, `static/index.html`, `tests/test_m4.py`, `scripts/evaluate_answers.py`.
