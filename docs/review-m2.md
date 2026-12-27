# Review Packet — M2

**Built:** Text-based PDF ingestion through FastAPI, page-bounded chunking, SQLite storage of the original PDF plus chunks, document listing and chunk inspection. Stable SHA-256 document IDs and deterministic chunk IDs; duplicate bytes retain first metadata. 21 automated tests passed (11 new). The real HTTP server also passed an upload/list/inspect smoke test with a generated multi-page PDF. Qwen3.5:4B is the provisional default after the user's successful M1 runs.

**Decisions:** pypdf over PyMuPDF for permissive licensing; page-local 1200-character chunks with up to 150 characters of overlap over cross-page or token-based chunks for simple traceable citations; SQLite BLOB for original PDF rather than separate loose files for atomic import. PDF pages are one-based physical indices. Validate upload limits, reject encrypted/textless PDFs, and reject cross-origin uploads. Only metadata/chunks are returned, never raw PDF bytes.

**Open doubts:** Real lecture-slide reading order, equations and multi-column extraction quality still need checking on actual material. Character limits are not exact token limits; M3 must control embedding truncation. Blank/image-only pages are skipped; OCR is later. Limits do not sandbox hostile PDFs or cap multipart parsing before endpoint validation. Model choice remains provisional; M1 output was capped at 512 tokens.

**Next:** Import real course PDFs; freeze 15 answerable + 5 unanswerable questions with expected file/page(s) before implementing M3 retrieval.

**Code requiring review:** `studyvault/documents.py`, `studyvault/storage.py`, changed document routes in `studyvault/main.py`, `tests/test_m2.py`, and two new dependencies in `requirements.txt`.
