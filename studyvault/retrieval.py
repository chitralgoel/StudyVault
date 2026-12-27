"""Exact cosine retrieval with model-identity checks and atomic indexing."""
import numpy as np
from .embeddings import BATCH_SIZE, EmbeddingIdentity, LocalEmbeddings
from .storage import DocumentStore


class RetrievalError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def decode_vector(row: dict, identity: EmbeddingIdentity) -> np.ndarray | None:
    if (row["model"], row["model_digest"], row["prefix_version"]) != (identity.model, identity.digest, identity.prefix_version):
        return None
    dimensions, blob = row["dimensions"], row["vector"]
    if not isinstance(dimensions, int) or not 1 <= dimensions <= 8192 or not isinstance(blob, bytes) or len(blob) != 4 * dimensions:
        return None
    vector = np.frombuffer(blob, dtype="<f4")
    norm = np.linalg.norm(vector.astype(np.float64))
    if not np.isfinite(vector).all() or not np.isfinite(norm) or not np.isclose(norm, 1, rtol=1e-4, atol=1e-5):
        return None
    return vector


def _source(row: dict, score: float) -> dict:
    return {"chunk_id": row["id"], "document_id": row["document_id"], "filename": row["filename"],
            "page": row["page"], "ordinal": row["ordinal"], "text": row["text"], "score": float(score)}


class Retriever:
    def __init__(self, store: DocumentStore, provider: LocalEmbeddings):
        self.store = store
        self.provider = provider

    def index(self, document_id: str) -> dict:
        rows = self.store.index_rows([document_id])
        if rows is None:
            raise RetrievalError(404, "Document not found.")
        if not rows:
            raise RetrievalError(409, "Document contains no chunks.")
        identity = self.provider.identity()
        existing = [decode_vector(row, identity) for row in rows]
        reused = all(v is not None for v in existing) and len({v.size for v in existing if v is not None}) == 1
        if not reused:
            vectors = []
            dimensions = None
            for offset in range(0, len(rows), BATCH_SIZE):
                batch = rows[offset:offset+BATCH_SIZE]
                result = self.provider.embed([row["text"] for row in batch], query=False)
                for row, vector in zip(batch, result, strict=True):
                    if dimensions is None:
                        dimensions = vector.size
                    if vector.size != dimensions:
                        raise RetrievalError(502, "Embedding dimensions changed while indexing.")
                    vectors.append((row["id"], vector.size, vector.astype("<f4").tobytes()))
            if self.provider.identity() != identity:
                raise RetrievalError(409, "Embedding model changed during indexing; retry.")
            self.store.replace_vectors(document_id, identity.model, identity.digest, identity.prefix_version, vectors)
        else:
            dimensions = existing[0].size
        return {"document_id": document_id, "indexed_chunks": len(rows), "embedding_model": identity.model,
                "model_digest": identity.digest, "dimensions": dimensions, "reused": bool(reused)}

    def search(self, question: str, document_ids: list[str], top_k: int = 5) -> list[dict]:
        rows = self.store.index_rows(document_ids)
        if rows is None:
            raise RetrievalError(404, "One or more selected documents do not exist.")
        if not rows:
            raise RetrievalError(409, "No chunks in selected documents.")
        identity = self.provider.identity()
        vectors = [decode_vector(row, identity) for row in rows]
        if any(vector is None for vector in vectors) or len({vector.size for vector in vectors if vector is not None}) != 1:
            raise RetrievalError(409, "One or more selected documents need indexing or re-indexing for the current embedding model.")
        query = self.provider.embed([question], query=True)[0]
        if self.provider.identity() != identity:
            raise RetrievalError(409, "Embedding model changed during search; retry.")
        if query.size != vectors[0].size:
            raise RetrievalError(409, "Embedding dimensions changed; re-index the selected documents.")
        matrix = np.stack(vectors)
        scores = np.clip(matrix @ query, -1.0, 1.0)
        # Stable ordering makes exact ties deterministic. Rows are sorted by file ID, page, ordinal.
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [_source(rows[i], scores[i]) for i in order]
