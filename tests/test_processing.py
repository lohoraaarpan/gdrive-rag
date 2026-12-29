"""Unit tests for text extraction, normalization, and chunking."""
import pymupdf
import pytest
from processing.chunker import chunk_pages, process_documents
from processing.extractor import clean_text, extract_pdf, extract_txt


def test_clean_text_normalizes_whitespace_and_hyphens():
    raw = "Refund   policy\r\n\r\n\r\ncompli-\nance   rules.\t\tEnd."
    assert clean_text(raw) == "Refund policy\n\ncompliance rules. End."


def test_extract_txt_and_chunk_metadata(tmp_path):
    p = tmp_path / "doc1.txt"
    p.write_text(" ".join([f"Sentence {i} explains company policy." for i in range(60)]), encoding="utf-8")

    pages = extract_txt(str(p))
    assert len(pages) == 1

    meta = {"doc_id": "abc123", "file_name": "policy.txt", "local_path": str(p), "source": "gdrive"}
    chunks = chunk_pages(pages, meta, target_words=40, overlap_words=10)

    assert len(chunks) >= 2
    assert chunks[0]["doc_id"] == "abc123"
    assert chunks[0]["file_name"] == "policy.txt"
    assert chunks[0]["source"] == "gdrive"
    assert chunks[0]["chunk_id"] == "abc123_c0000"
    # Verify overlap between chunk 0 and chunk 1
    assert any(w in chunks[1]["text"] for w in chunks[0]["text"].split()[-10:])


def test_extract_pdf_and_process_documents(tmp_path):
    pdf_path = tmp_path / "refund.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Refund Policy: Customers may request a full refund within 30 days of purchase.")
    doc.save(str(pdf_path))
    doc.close()

    chunks, errors = process_documents(
        [{"doc_id": "pdf1", "file_name": "refund.pdf", "local_path": str(pdf_path), "source": "gdrive"}]
    )
    assert errors == []
    assert len(chunks) == 1
    assert "30 days" in chunks[0]["text"]
    assert chunks[0]["pages"] == [1]


def test_latin1_and_corrupt_file_skipping(tmp_path):
    latin_p = tmp_path / "latin1.txt"
    latin_p.write_bytes("Café menu: ₹100".encode("latin-1", errors="replace"))
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"not a real pdf")

    chunks, errors = process_documents([
        {"doc_id": "l1", "file_name": "latin1.txt", "local_path": str(latin_p), "source": "gdrive"},
        {"doc_id": "b1", "file_name": "corrupt.pdf", "local_path": str(bad_pdf), "source": "gdrive"},
    ])
    assert len(chunks) == 1
    assert "Caf" in chunks[0]["text"]
    assert len(errors) == 1
    assert errors[0]["doc_id"] == "b1"


def test_empty_txt_raises(tmp_path):
    p = tmp_path / "empty.txt"
    p.write_text("   \n\n  ", encoding="utf-8")
    with pytest.raises(ValueError):
        extract_txt(str(p))