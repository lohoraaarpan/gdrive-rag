"""Sentence-aware overlapping chunker with document metadata."""
import re
import config as C
from processing.extractor import extract_document

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")


def _word_count(text: str) -> int:
    return len(text.split())


def chunk_pages(
    pages: list[dict],
    doc_meta: dict,
    target_words: int = C.CHUNK_WORDS,
    overlap_words: int = C.CHUNK_OVERLAP,
) -> list[dict]:
    """Split extracted pages into overlapping chunks with doc_id, file_name, and source metadata."""
    chunks: list[dict] = []
    buf: list[str] = []
    buf_pages: set[int] = set()

    def flush(force: bool = False) -> None:
        nonlocal buf, buf_pages
        if not buf:
            return
        text = " ".join(buf).strip()
        if _word_count(text) >= 10 or (force and not chunks and text):
            chunks.append(
                {
                    "chunk_id": f"{doc_meta['doc_id']}_c{len(chunks):04d}",
                    "doc_id": doc_meta["doc_id"],
                    "file_name": doc_meta["file_name"],
                    "source": doc_meta.get("source", "gdrive"),
                    "pages": sorted(buf_pages),
                    "text": text,
                }
            )
        # Carry trailing sentences forward for overlap
        tail: list[str] = []
        n = 0
        for sent in reversed(buf):
            n += _word_count(sent)
            tail.insert(0, sent)
            if n >= overlap_words:
                break
        buf = tail
        buf_pages = set()

    for page in pages:
        for sent in SENT_SPLIT.split(page["text"]):
            sent = sent.strip()
            if not sent:
                continue
            if _word_count(sent) > target_words:
                words = sent.split()
                parts = [
                    " ".join(words[i : i + target_words])
                    for i in range(0, len(words), target_words)
                ]
            else:
                parts = [sent]

            for part in parts:
                buf.append(part)
                buf_pages.add(page["page"])
                if _word_count(" ".join(buf)) >= target_words:
                    flush()

    flush(force=True)
    return chunks


def process_documents(updated_files: list[dict]) -> list[dict]:
    """Extract and chunk a list of synced Drive file descriptors."""
    all_chunks: list[dict] = []
    for doc_info in updated_files:
        pages = extract_document(doc_info)
        all_chunks.extend(chunk_pages(pages, doc_info))
    return all_chunks