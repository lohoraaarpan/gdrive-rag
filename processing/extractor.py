"""Text extraction and normalization for PDF, DOCX, TXT, and exported Google Docs."""
import os
import re
import xml.etree.ElementTree as ET
import zipfile
import pymupdf


def clean_text(text: str) -> str:
    """Normalize line endings, rejoin hyphenated wraps, and collapse extra whitespace."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"-\n([a-zA-Z])", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf(path: str) -> list[dict]:
    """Extract text page-by-page from a PDF in reading order."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"PDF not found: {path}")

    try:
        doc = pymupdf.open(path)
    except Exception as e:
        raise ValueError(f"Failed to open PDF '{path}': {e}") from e

    pages: list[dict] = []
    with doc:
        if doc.needs_pass:
            raise ValueError(f"Password-protected PDF cannot be read: {path}")
        if doc.page_count == 0:
            raise ValueError(f"PDF has no pages: {path}")
        for i, page in enumerate(doc, start=1):
            mid = page.rect.width / 2
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]
            # Sort left column top->bottom, then right column top->bottom (handles 1- or 2-column)
            blocks.sort(key=lambda b: (0 if b[0] < mid - 20 else 1, round(b[1]), b[0]))
            text = clean_text("\n".join(b[4] for b in blocks))
            if text:
                pages.append({"page": i, "text": text})

    if sum(len(p["text"]) for p in pages) < 50:
        raise ValueError(f"No extractable text in '{path}' (scanned PDF? OCR not supported).")
    return pages


def extract_txt(path: str) -> list[dict]:
    """Extract and normalize text from a .txt file or exported Google Doc (UTF-8 with latin-1 fallback)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Text file not found: {path}")
    with open(path, "rb") as f:
        raw = f.read()
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        decoded = raw.decode("latin-1")
    text = clean_text(decoded)
    if not text:
        raise ValueError(f"Empty text file: {path}")
    return [{"page": 1, "text": text}]


def extract_docx(path: str) -> list[dict]:
    """Extract and normalize text from a .docx file using built-in zipfile + XML."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"DOCX not found: {path}")
    try:
        with zipfile.ZipFile(path) as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        paras = [
            "".join(t.text or "" for t in p.findall(".//w:t", ns)).strip()
            for p in root.findall(".//w:p", ns)
        ]
        text = clean_text("\n".join(p for p in paras if p))
    except Exception as e:
        raise ValueError(f"Failed to read DOCX '{path}': {e}") from e
    if not text:
        raise ValueError(f"Empty DOCX file: {path}")
    return [{"page": 1, "text": text}]


def extract_document(doc_info: dict) -> list[dict]:
    """Dispatch extraction based on file extension."""
    path = doc_info["local_path"].lower()
    if path.endswith(".pdf"):
        return extract_pdf(doc_info["local_path"])
    if path.endswith(".docx"):
        return extract_docx(doc_info["local_path"])
    return extract_txt(doc_info["local_path"])