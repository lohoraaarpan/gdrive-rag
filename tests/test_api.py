"""End-to-end API tests for /health, /sync-drive, and /ask."""
from fastapi.testclient import TestClient
import api.main as app_mod
from search.vector_store import VectorStore


def test_api_sync_and_ask(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_EMBEDDINGS", "1")
    monkeypatch.setenv("FAKE_LLM", "1")
    app_mod.embed_query.cache_clear()
    monkeypatch.setattr(app_mod.C, "MIN_SIM", 0.2)

    test_store = VectorStore(data_dir=str(tmp_path / "store"))
    monkeypatch.setattr(app_mod, "store", test_store)

    txt_file = tmp_path / "refund.txt"
    txt_file.write_text("Customers may request a full refund within 30 days of delivery.", encoding="utf-8")

    def fake_sync(folder_id=None):
        return {
            "updated": [
                {
                    "doc_id": "doc1",
                    "file_name": "Refund_Policy.pdf",
                    "folder_path": "Policies",
                    "mime_type": "text/plain",
                    "local_path": str(txt_file),
                    "source": "gdrive",
                }
            ],
            "deleted": [],
            "skipped": 0,
        }

    monkeypatch.setattr(app_mod, "sync_drive", fake_sync)

    client = TestClient(app_mod.app)

    # /ask before sync -> 400
    r0 = client.post("/ask", json={"query": "What is our refund policy?"})
    assert r0.status_code == 400

    # /sync-drive -> indexes 1 chunk
    r1 = client.post("/sync-drive", json={"folder_id": "test_folder"})
    assert r1.status_code == 200
    assert r1.json()["chunks_indexed"] == 1

    # /ask in-scope -> returns grounded answer + sources
    r2 = client.post("/ask", json={"query": "full refund within 30 days"})
    assert r2.status_code == 200
    assert "Refund_Policy.pdf" in r2.json()["sources"]

    # /ask with unrelated query -> refuses cleanly
    r3 = client.post("/ask", json={"query": "Who won the cricket world cup?"})
    assert r3.status_code == 200
    assert r3.json()["sources"] == []
