# Review Packet — M3

**Built:** M2 upload/list now reports `no_text_pages` using physical page numbers, including pre-existing databases. M3 adds explicit indexing, local Nomic embeddings, persistent vectors, document-scoped exact cosine search, and a user-authored evaluation runner. 31 cumulative tests passed (10 new) with simulated Ollama. Old M2 databases open without destructive migration.

**Decisions:** NumPy exact cosine rather than FAISS for a small corpus; normalized little-endian float32 vectors stored with embedding name, installed model digest, dimensions and prefix version. Atomic full-document replacement prevents mixed or partial indexes. Nomic document/query prefixes are distinct; `truncate=false` rejects oversized embedding inputs. Selecting documents with stale/missing vectors returns 409 until re-indexed. Explicit indexing rather than coupling parsing to Ollama preserves M2 functionality. Browser cross-origin writes are rejected.

**Open doubts:** Actual Nomic quality and speed require the user's laptop. The user's own frozen 20 questions are still pending, so real top-1/top-5 scores cannot be claimed. The runner resolves document identity, measures both scores and reports every miss; unanswerable cases are separate M4 abstention checks. The original assistant-written set is a draft only.

**Next:** M4 builds constrained JSON cited answers, strict chunk-ID validation and an offline plain HTML page. Run real retrieval and manual grounding checks once the dataset is authored.

**Review code:** `embeddings.py`, `retrieval.py`, `storage.py` (new schema/summary/index methods), new routes in `main.py`, `scripts/evaluate_retrieval.py`, `tests/test_m3.py`.
