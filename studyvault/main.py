"""M4: offline PDF Q&A and cited answers."""
from dataclasses import asdict
from base64 import b64encode
from hashlib import sha256
from pathlib import Path
import os
import re
import sqlite3
from urllib.parse import quote
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse, HTMLResponse
from pydantic import BaseModel, StringConstraints, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .config import Model, Settings
from .documents import CHUNK_VERSION, MAX_PDF_BYTES, DocumentError, parse_pdf
from .ollama import LocalOllama, OllamaError
from .storage import DocumentStore
from .embeddings import LocalEmbeddings
from .retrieval import Retriever, RetrievalError
from .rag import RagService, RagError


class ModelTestRequest(BaseModel):
    prompt: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=3000)]
    model: Model | None = None


DocumentId = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    document_ids: Annotated[list[DocumentId], Field(min_length=1, max_length=20)]

    @field_validator("document_ids")
    @classmethod
    def unique_ids(cls, ids):
        if len(ids) != len(set(ids)):
            raise ValueError("Document IDs must be unique")
        return ids


class SearchRequest(AskRequest):
    top_k: Annotated[int, Field(ge=1, le=20)] = 5


def create_app(settings: Settings | None = None, provider: LocalOllama | None = None,
               db_path: Path | None = None, embedding_provider: LocalEmbeddings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    provider = provider or LocalOllama(settings)
    store = DocumentStore(db_path or Path(os.environ.get("STUDYVAULT_DB_PATH", "data/studyvault.sqlite3")))
    retriever = Retriever(store, embedding_provider or LocalEmbeddings(settings))
    rag = RagService(retriever, provider, settings)
    app = FastAPI(title="StudyVault AI", version="0.4.0-m4")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.middleware("http")
    async def same_origin_writes(request: Request, call_next):
        # Browser form submissions can be cross-origin even without CORS headers.
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("origin")
            if ((origin and origin != f"{request.url.scheme}://{request.headers.get('host', '')}")
                    or request.headers.get("sec-fetch-site") == "cross-site"):
                return JSONResponse({"detail": "Cross-origin writes are not allowed."}, status_code=403)
        return await call_next(request)

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home():
        html = (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
        # Hash the two known inline assets; prohibit external or injected scripts/styles.
        def asset_hash(tag: str) -> str:
            content = re.search(f"<{tag}>(.*?)</{tag}>", html, flags=re.DOTALL).group(1)
            return "'sha256-" + b64encode(sha256(content.encode("utf-8")).digest()).decode("ascii") + "'"
        policy = (f"default-src 'none'; script-src {asset_hash('script')}; style-src {asset_hash('style')}; "
                  "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        return HTMLResponse(html, headers={"Cache-Control":"no-store", "X-Content-Type-Options":"nosniff", "Content-Security-Policy":policy})

    @app.get("/health")
    def health():
        # App liveness only; inference and document endpoints test their own readiness.
        return {"status": "ok", "milestone": "M4", "default_model": settings.model,
                "context_length": settings.num_ctx, "embedding_model": settings.embedding_model, "mode": "local"}

    @app.post("/api/model-test")
    def model_test(request: ModelTestRequest):
        """Ungrounded smoke test only; document answers arrive in M4."""
        try:
            return asdict(provider.generate(request.prompt, request.model))
        except OllamaError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc

    @app.post("/api/documents", status_code=201)
    def upload_document(response: Response, file: Annotated[UploadFile, File()]):
        """Import a text-based PDF. Identical file bytes are deduplicated."""
        try:
            pdf = file.file.read(MAX_PDF_BYTES + 1)
            parsed = parse_pdf(pdf, file.filename)
            document, created = store.insert(parsed, CHUNK_VERSION)
        except DocumentError as exc:
            raise HTTPException(exc.status, str(exc)) from exc
        except (sqlite3.Error, OSError) as exc:
            raise HTTPException(503, "Could not persist the document to local storage.") from exc
        if not created:
            response.status_code = 200
        return {**document, "created": created}

    @app.get("/api/documents")
    def list_documents():
        """List indexed file metadata without returning raw PDF contents."""
        try:
            return store.list_documents()
        except (sqlite3.Error, OSError) as exc:
            raise HTTPException(503, "Local document storage is unavailable.") from exc

    @app.get("/api/documents/{document_id}/chunks")
    def inspect_chunks(document_id: DocumentId, page: Annotated[int | None, Query(ge=1)] = None,
                       limit: Annotated[int, Query(ge=1, le=100)] = 50,
                       offset: Annotated[int, Query(ge=0)] = 0):
        """Inspect stored chunks, optionally limiting the results to a PDF page."""
        try:
            chunks = store.get_chunks(document_id, page, limit, offset)
        except (sqlite3.Error, OSError) as exc:
            raise HTTPException(503, "Local document storage is unavailable.") from exc
        if chunks is None:
            raise HTTPException(404, "Document not found.")
        return chunks

    @app.post("/api/documents/{document_id}/index")
    def index_document(document_id: DocumentId):
        """Generate and persist a complete index for the installed embedding model."""
        try:
            return retriever.index(document_id)
        except (OllamaError, RetrievalError) as exc:
            raise HTTPException(exc.status, str(exc)) from exc
        except (sqlite3.Error, OSError, ValueError) as exc:
            raise HTTPException(503, "Could not persist the local index.") from exc

    @app.post("/api/search")
    def search(request: SearchRequest):
        """Return exact cosine top-k chunks from explicitly selected documents."""
        try:
            return {"results": retriever.search(request.question, request.document_ids, request.top_k)}
        except (OllamaError, RetrievalError) as exc:
            raise HTTPException(exc.status, str(exc)) from exc
        except (sqlite3.Error, OSError) as exc:
            raise HTTPException(503, "Local document storage is unavailable.") from exc

    @app.post("/api/ask")
    def ask(request: AskRequest):
        """Answer from retrieved chunks only; citations are resolved by the backend."""
        try:
            return rag.answer(request.question, request.document_ids)
        except (OllamaError, RetrievalError, RagError) as exc:
            raise HTTPException(exc.status, str(exc)) from exc
        except (sqlite3.Error, OSError) as exc:
            raise HTTPException(503, "Local document storage is unavailable.") from exc

    @app.get("/api/documents/{document_id}/pdf")
    def document_pdf(document_id: DocumentId):
        """Serve the stored original PDF so a citation may open its physical page."""
        try:
            item = store.get_pdf(document_id)
        except (sqlite3.Error, OSError) as exc:
            raise HTTPException(503, "Local document storage is unavailable.") from exc
        if item is None:
            raise HTTPException(404, "Document not found.")
        filename, pdf = item
        return Response(pdf, media_type="application/pdf", headers={"Content-Disposition":f"inline; filename*=UTF-8''{quote(filename, safe='')}",
            "X-Content-Type-Options":"nosniff", "Cache-Control":"no-store", "Content-Security-Policy":"frame-ancestors 'none'"})

    return app


app = create_app()
