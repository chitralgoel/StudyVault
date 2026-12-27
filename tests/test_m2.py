"""Real PDF fixtures assembled using pypdf; no models or network needed."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject

from studyvault.documents import CHUNK_SIZE, CHUNK_VERSION, DocumentError, parse_pdf, split_page
from studyvault.main import create_app
from studyvault.storage import DocumentStore


def make_pdf(*pages: str, encrypted=False) -> bytes:
    """Create a valid, multi-page PDF with a built-in Helvetica text resource."""
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(612, 792)
        font = DictionaryObject({NameObject('/Type'): NameObject('/Font'),
            NameObject('/Subtype'): NameObject('/Type1'), NameObject('/BaseFont'): NameObject('/Helvetica')})
        page[NameObject('/Resources')] = DictionaryObject({NameObject('/Font'): DictionaryObject({NameObject('/F1'): writer._add_object(font)})})
        stream = DecodedStreamObject()
        escaped = text.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')
        stream.set_data(f'BT /F1 12 Tf 50 700 Td ({escaped}) Tj ET'.encode())
        page[NameObject('/Contents')] = writer._add_object(stream)
    if encrypted:
        writer.encrypt("secret")
    data = BytesIO()
    writer.write(data)
    return data.getvalue()


class M2Tests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "data" / "test.sqlite3"
        self.client = TestClient(create_app(db_path=self.path), base_url="http://localhost")
        self.addCleanup(self.client.close)
        self.pdf = make_pdf("Paging divides memory into frames. " * 100, "TCP congestion control uses a window.", "")

    def upload(self, pdf=None, filename="Notes.pdf", headers=None):
        return self.client.post("/api/documents", files={"file": (filename, self.pdf if pdf is None else pdf, "application/pdf")}, headers=headers)

    def test_page_boundaries_and_metadata(self):
        parsed = parse_pdf(self.pdf, "Notes.pdf")
        self.assertEqual(parsed.page_count, 3)
        self.assertEqual(parsed.text_page_count, 2)
        self.assertEqual(parsed.id, sha256(self.pdf).hexdigest())
        self.assertEqual({c.page for c in parsed.chunks}, {1, 2})
        self.assertGreater(len(parsed.chunks), 2)
        for c in parsed.chunks:
            self.assertLessEqual(len(c.text), CHUNK_SIZE)
            self.assertEqual(c.document_id, parsed.id)
            if c.page == 1:
                self.assertNotIn("TCP", c.text)
            else:
                self.assertNotIn("Paging", c.text)
        self.assertEqual(len({c.id for c in parsed.chunks}), len(parsed.chunks))
        self.assertEqual(parsed.chunks, parse_pdf(self.pdf, "Other.pdf").chunks)

    def test_chunking_coverage_and_overlap(self):
        text = " ".join(f"word{i:04}" for i in range(150))
        chunks = split_page(text, size=100, overlap=20)
        original_words = text.split()
        for word in original_words:
            self.assertTrue(any(word in chunk.split() for chunk in chunks), word)
        self.assertTrue(set(chunks[0].split()) & set(chunks[1].split()))
        self.assertTrue(all(0 < len(c) <= 100 for c in chunks))
        self.assertEqual(split_page(" \n\t "), [])
        long_word = "x" * 1000
        pieces = split_page(long_word, size=100, overlap=20)
        self.assertTrue(all(0 < len(c) <= 100 for c in pieces))
        self.assertGreater(len(pieces), 1)

    def test_upload_list_inspect_persistence(self):
        r = self.upload()
        self.assertEqual(r.status_code, 201, r.text)
        doc = r.json()
        self.assertTrue(doc["created"])
        self.assertEqual(doc["page_count"], 3)
        self.assertEqual(doc["text_page_count"], 2)
        self.assertEqual(doc["chunk_version"], CHUNK_VERSION)
        with TestClient(create_app(db_path=self.path), base_url="http://localhost") as restarted:
            self.assertEqual(restarted.get("/api/documents").json()[0]["id"], doc["id"])
            chunks = restarted.get(f"/api/documents/{doc['id']}/chunks").json()
            self.assertEqual(len(chunks), doc["chunk_count"])
            page_two = restarted.get(f"/api/documents/{doc['id']}/chunks?page=2").json()
            self.assertEqual(len(page_two), 1)
            self.assertEqual(page_two[0]["page"], 2)
            self.assertEqual(page_two[0]["filename"], "Notes.pdf")
            self.assertIn("TCP", page_two[0]["text"])
            self.assertEqual(restarted.get(f"/api/documents/{doc['id']}/chunks?limit=1&offset=1").json(), chunks[1:2])
        with sqlite3.connect(self.path) as conn:
            self.assertEqual(conn.execute("SELECT pdf FROM documents").fetchone()[0], self.pdf)

    def test_duplicate_keeps_first_metadata(self):
        first = self.upload().json()
        duplicate = self.upload(filename="Different.pdf")
        self.assertEqual(duplicate.status_code, 200)
        self.assertFalse(duplicate.json()["created"])
        self.assertEqual(first["id"], duplicate.json()["id"])
        self.assertEqual(duplicate.json()["filename"], "Notes.pdf")
        self.assertEqual(len(self.client.get("/api/documents").json()), 1)
        self.assertEqual(len(self.client.get(f"/api/documents/{first['id']}/chunks").json()), first["chunk_count"])

    def test_filename_sanitized(self):
        parsed = parse_pdf(self.pdf, "../folder\\unsafe<name>.pdf")
        self.assertEqual(parsed.filename, "unsafe_name_.pdf")

    def test_invalid_pdf_and_extension(self):
        for data, name, status in ((b"not pdf", "a.pdf", 415), (self.pdf, "a.txt", 415), (b"%PDF-1.7\nbroken", "a.pdf", 422)):
            with self.subTest(name=name, data=data[:20]):
                self.assertEqual(self.upload(data, name).status_code, status)
        self.assertEqual(self.client.get("/api/documents").json(), [])

    def test_empty_and_encrypted_documents(self):
        for pdf, message in ((make_pdf(""), "OCR"), (make_pdf("private", encrypted=True), "Password")):
            r = self.upload(pdf)
            self.assertEqual(r.status_code, 422, r.text)
            self.assertIn(message, r.json()["detail"])
        self.assertEqual(self.client.get("/api/documents").json(), [])

    def test_size_and_page_limit(self):
        with patch("studyvault.documents.MAX_PDF_BYTES", 10):
            self.assertEqual(self.upload().status_code, 413)
        with patch("studyvault.documents.MAX_PAGES", 1):
            self.assertEqual(self.upload().status_code, 422)
        with patch("studyvault.documents.MAX_TEXT_CHARS", 10):
            self.assertEqual(self.upload().status_code, 422)
        self.assertEqual(self.client.get("/api/documents").json(), [])

    def test_missing_document_and_bad_input(self):
        self.assertEqual(self.client.get("/api/documents/" + "a"*64 + "/chunks").status_code, 404)
        self.assertEqual(self.client.get("/api/documents/not-an-id/chunks").status_code, 422)
        self.assertEqual(self.client.get("/api/documents/" + "a"*64 + "/chunks?page=0").status_code, 422)

    def test_cross_origin_upload_rejected(self):
        self.assertEqual(self.upload(headers={"Origin":"https://evil.example"}).status_code, 403)
        self.assertEqual(self.upload(headers={"Origin":"http://localhost"}).status_code, 201)

    def test_transaction_rolls_back_on_chunk_error(self):
        from dataclasses import replace
        parsed = parse_pdf(self.pdf, "Notes.pdf")
        invalid = replace(parsed, chunks=(parsed.chunks[0], parsed.chunks[0]))
        store = DocumentStore(self.path)
        with self.assertRaises(sqlite3.IntegrityError):
            store.insert(invalid, CHUNK_VERSION)
        self.assertEqual(store.list_documents(), [])
        self.assertIsNone(store.get(parsed.id))


if __name__ == "__main__":
    unittest.main()
