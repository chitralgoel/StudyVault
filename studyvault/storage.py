"""A local SQLite repository; a document and its chunks commit together."""
from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator

from .documents import ParsedDocument

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    pdf BLOB NOT NULL,
    page_count INTEGER NOT NULL CHECK(page_count > 0),
    text_page_count INTEGER NOT NULL CHECK(text_page_count > 0 AND text_page_count <= page_count),
    chunk_count INTEGER NOT NULL CHECK(chunk_count > 0),
    chunk_version TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page INTEGER NOT NULL CHECK(page > 0),
    ordinal INTEGER NOT NULL CHECK(ordinal > 0),
    text TEXT NOT NULL CHECK(length(text) > 0),
    UNIQUE(document_id, page, ordinal)
);
CREATE INDEX IF NOT EXISTS idx_chunks_document_page ON chunks(document_id, page, ordinal);
CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id TEXT PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    model_digest TEXT NOT NULL,
    prefix_version TEXT NOT NULL,
    dimensions INTEGER NOT NULL CHECK(dimensions > 0),
    vector BLOB NOT NULL
);
"""
SUMMARY = "id, filename, page_count, text_page_count, chunk_count, chunk_version, created_at"


class DocumentStore:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.executescript(SCHEMA)
            with connection:
                yield connection
        finally:
            connection.close()

    @staticmethod
    def _summary(conn: sqlite3.Connection, row: sqlite3.Row) -> dict:
        result = dict(row)
        text_pages = {r[0] for r in conn.execute("SELECT DISTINCT page FROM chunks WHERE document_id = ?", (row["id"],))}
        result["no_text_pages"] = [page for page in range(1, row["page_count"] + 1) if page not in text_pages]
        return result

    def get(self, document_id: str) -> dict | None:
        with self.connection() as conn:
            row = conn.execute(f"SELECT {SUMMARY} FROM documents WHERE id = ?", (document_id,)).fetchone()
            return self._summary(conn, row) if row else None

    def insert(self, parsed: ParsedDocument, chunk_version: str) -> tuple[dict, bool]:
        with self.connection() as conn:
            # Serialize writers; a duplicate upload is safe even if requests race.
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(f"SELECT {SUMMARY} FROM documents WHERE id = ?", (parsed.id,)).fetchone()
            if existing:
                return self._summary(conn, existing), False
            conn.execute("""INSERT INTO documents
                (id, filename, pdf, page_count, text_page_count, chunk_count, chunk_version)
                VALUES (?, ?, ?, ?, ?, ?, ?)""", (parsed.id, parsed.filename, parsed.pdf,
                parsed.page_count, parsed.text_page_count, len(parsed.chunks), chunk_version))
            conn.executemany("INSERT INTO chunks (id, document_id, page, ordinal, text) VALUES (?, ?, ?, ?, ?)",
                [(c.id, c.document_id, c.page, c.ordinal, c.text) for c in parsed.chunks])
            row = conn.execute(f"SELECT {SUMMARY} FROM documents WHERE id = ?", (parsed.id,)).fetchone()
            return self._summary(conn, row), True

    def list_documents(self) -> list[dict]:
        with self.connection() as conn:
            return [self._summary(conn, row) for row in conn.execute(f"SELECT {SUMMARY} FROM documents ORDER BY created_at DESC, id").fetchall()]

    def get_chunks(self, document_id: str, page: int | None, limit: int, offset: int) -> list[dict] | None:
        with self.connection() as conn:
            if conn.execute("SELECT 1 FROM documents WHERE id = ?", (document_id,)).fetchone() is None:
                return None
            sql = """SELECT c.id, c.document_id, d.filename, c.page, c.ordinal, c.text
                FROM chunks c JOIN documents d ON c.document_id = d.id WHERE c.document_id = ?"""
            params = [document_id]
            if page is not None:
                sql += " AND c.page = ?"
                params.append(page)
            sql += " ORDER BY c.page, c.ordinal LIMIT ? OFFSET ?"
            params.extend([limit, offset])
            return [dict(row) for row in conn.execute(sql, params)]

    def index_rows(self, document_ids: list[str]) -> list[dict] | None:
        """Read a consistent snapshot of chunks and any corresponding vectors."""
        if not document_ids:
            return []
        placeholders = ",".join("?" for _ in document_ids)
        with self.connection() as conn:
            conn.execute("BEGIN")
            known = {r[0] for r in conn.execute(f"SELECT id FROM documents WHERE id IN ({placeholders})", document_ids)}
            if known != set(document_ids):
                return None
            rows = conn.execute(f"""SELECT c.id, c.document_id, d.filename, c.page, c.ordinal, c.text,
                e.model, e.model_digest, e.prefix_version, e.dimensions, e.vector
                FROM chunks c JOIN documents d ON c.document_id = d.id
                LEFT JOIN embeddings e ON e.chunk_id = c.id
                WHERE c.document_id IN ({placeholders}) ORDER BY c.document_id, c.page, c.ordinal""", document_ids)
            return [dict(row) for row in rows]

    def replace_vectors(self, document_id: str, model: str, digest: str, prefix_version: str,
                        vectors: list[tuple[str, int, bytes]]) -> None:
        """Replace a document's complete index atomically, preserving prior vectors on failure."""
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            chunk_ids = {r[0] for r in conn.execute("SELECT id FROM chunks WHERE document_id = ?", (document_id,))}
            if chunk_ids != {v[0] for v in vectors} or len(vectors) != len(chunk_ids) or not chunk_ids:
                raise ValueError("Index must cover every chunk exactly once.")
            conn.execute("DELETE FROM embeddings WHERE chunk_id IN (SELECT id FROM chunks WHERE document_id = ?)", (document_id,))
            conn.executemany("""INSERT INTO embeddings (chunk_id, model, model_digest, prefix_version, dimensions, vector)
                VALUES (?, ?, ?, ?, ?, ?)""", [(chunk_id, model, digest, prefix_version, dimensions, vector)
                for chunk_id, dimensions, vector in vectors])

    def get_pdf(self, document_id: str) -> tuple[str, bytes] | None:
        with self.connection() as conn:
            row = conn.execute("SELECT filename, pdf FROM documents WHERE id = ?", (document_id,)).fetchone()
            return (row["filename"], row["pdf"]) if row else None
