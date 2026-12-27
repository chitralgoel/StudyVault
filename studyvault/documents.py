"""PDF ingestion with deterministic, page-local character chunks."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import re
import unicodedata

from pypdf import PdfReader

MAX_PDF_BYTES = 25 * 1024 * 1024
MAX_PAGES = 500
MAX_TEXT_CHARS = 2_000_000
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
CHUNK_VERSION = "page-char-v1"


class DocumentError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    page: int
    ordinal: int
    text: str


@dataclass(frozen=True)
class ParsedDocument:
    id: str
    filename: str
    pdf: bytes
    page_count: int
    text_page_count: int
    chunks: tuple[Chunk, ...]


def safe_filename(filename: str | None) -> str:
    # This name is metadata only, never a path used for writing files.
    name = (filename or "document.pdf").replace("\\", "/").rsplit("/", 1)[-1]
    name = unicodedata.normalize("NFC", name)
    name = "".join(c for c in name if not unicodedata.category(c).startswith("C"))
    name = re.sub(r'[<>:"|?*]', "_", name).strip(" .")
    if not name.lower().endswith(".pdf"):
        raise DocumentError(415, "Only PDF files are supported.")
    return (name[:-4][:176].strip(" .") or "document") + ".pdf"


def split_page(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Normalize whitespace, prefer word boundaries, and never cross a page."""
    if size < 2 or not 0 <= overlap < size // 2:
        raise ValueError("Require positive size and overlap smaller than half a chunk")
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end + 1)
            if cut > start:
                end = cut
        if text[start:end].strip():
            chunks.append(text[start:end].strip())
        if end == len(text):
            break
        next_start = max(start + 1, end - overlap)
        # Preserve overlap when possible; avoid splitting ordinary words.
        if next_start > 0 and text[next_start - 1] != " " and text[next_start] != " ":
            boundary = text.find(" ", next_start, end)
            if boundary != -1:
                next_start = boundary + 1
        while next_start < end and text[next_start] == " ":
            next_start += 1
        start = next_start
    return chunks


def parse_pdf(pdf: bytes, filename: str | None) -> ParsedDocument:
    name = safe_filename(filename)
    if len(pdf) > MAX_PDF_BYTES:
        raise DocumentError(413, "PDF exceeds the 25 MiB upload limit.")
    if not pdf.startswith(b"%PDF-"):
        raise DocumentError(415, "File does not have a valid PDF header.")
    document_id = sha256(pdf).hexdigest()
    try:
        reader = PdfReader(BytesIO(pdf), strict=False)
        if reader.is_encrypted:
            raise DocumentError(422, "Password-protected PDFs are not supported yet.")
        page_count = len(reader.pages)
        if not 1 <= page_count <= MAX_PAGES:
            raise DocumentError(422, "PDF must contain between 1 and 500 pages.")
        text_pages, total_chars, chunks = 0, 0, []
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            total_chars += len(text)
            if total_chars > MAX_TEXT_CHARS:
                raise DocumentError(422, "PDF contains too much extracted text.")
            pieces = split_page(text)
            if pieces:
                text_pages += 1
            for ordinal, piece in enumerate(pieces, start=1):
                key = f"{document_id}:{CHUNK_VERSION}:{page_number}:{ordinal}"
                chunk_id = "c_" + sha256(key.encode()).hexdigest()[:24]
                chunks.append(Chunk(chunk_id, document_id, page_number, ordinal, piece))
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(422, "PDF could not be parsed. It may be damaged or unsupported.") from exc
    if not chunks:
        raise DocumentError(422, f"No extractable text on PDF pages 1–{page_count}. Scanned PDFs require OCR, which is not supported yet.")
    return ParsedDocument(document_id, name, pdf, page_count, text_pages, tuple(chunks))
