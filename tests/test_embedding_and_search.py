"""Unit tests for batched embedding and FAISS vector store (upsert, delete, metadata filter)."""
import numpy as np
from embedding.embedder import embed_query, embed_texts
from search.vector_store import VectorStore


def test_embedder_and_cache(monkeypatch):
    monkeypatch.setenv("FAKE_EMBEDDINGS", "1")
    embed_query.cache_clear()

    vecs = embed_texts(["Refund policy allows 30 days.", "Compliance training is mandatory."])
    assert vecs.shape == (2, 384)
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)

    q1 = embed_query("What is our refund policy?")
    q2 = embed_query("What is our refund policy?")
    assert q1 == q2
    assert embed_query.cache_info().hits == 1


def test_vector_store_upsert_filter_and_delete(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_EMBEDDINGS", "1")
    store = VectorStore(data_dir=str(tmp_path))

    chunks = [
        {"chunk_id": "d1_c0000", "doc_id": "d1", "file_name": "Refund_Policy.pdf", "folder_path": "Policies", "source": "gdrive", "text": "Customers get a full refund within 30 days."},
        {"chunk_id": "d2_c0000", "doc_id": "d2", "file_name": "Leave_Policy.txt", "folder_path": "HR", "source": "gdrive", "text": "Interns receive 12 earned leaves per year."},
    ]
    vecs = embed_texts([c["text"] for c in chunks])
    assert store.upsert_chunks(chunks, vecs) == 2

    # Reload from disk to verify persistence
    reloaded = VectorStore(data_dir=str(tmp_path))
    q = embed_query("refund within 30 days")
    hits = reloaded.search(q, top_k=2, min_sim=0.1)
    assert hits[0]["file_name"] == "Refund_Policy.pdf"

    # Metadata filter restricts to HR folder
    hr_hits = reloaded.search(q, top_k=2, min_sim=0.0, filters={"folder_path": "HR"})
    assert len(hr_hits) == 1
    assert hr_hits[0]["doc_id"] == "d2"

    # Delete d1
    assert reloaded.delete_docs(["d1"]) == 1
    assert len(reloaded.meta) == 1
