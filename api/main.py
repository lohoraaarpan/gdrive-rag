"""FastAPI application: POST /sync-drive, POST /ask, and GET /health."""
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import config as C
from api.llm import generate_answer
from connectors.gdrive import sync_drive
from embedding.embedder import embed_query, embed_texts
from processing.chunker import process_documents
from search.vector_store import VectorStore

app = FastAPI(title="gdrive-rag", description="Personal ChatGPT over Google Drive")
store = VectorStore()


class SyncIn(BaseModel):
    folder_id: str | None = None


class AskIn(BaseModel):
    query: str = Field(min_length=2, max_length=1000)
    top_k: int = Field(default=C.TOP_K, ge=1, le=20)
    filters: dict[str, str] | None = None


@app.get("/health")
def health():
    return {"status": "ok", "indexed_chunks": len(store.meta)}


@app.post("/sync-drive")
def sync_drive_endpoint(body: SyncIn | None = None):
    fid = (body.folder_id if body else None) or C.GDRIVE_FOLDER_ID
    if not fid:
        raise HTTPException(400, "folder_id is required (pass in body or set GDRIVE_FOLDER_ID)")

    try:
        sync_res = sync_drive(folder_id=fid)
    except FileNotFoundError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(502, f"Google Drive sync failed: {e}")

    deleted_removed = store.delete_docs(sync_res["deleted"])
    chunks, skipped_errors = process_documents(sync_res["updated"])
    indexed = 0
    if chunks:
        vecs = embed_texts([c["text"] for c in chunks])
        indexed = store.upsert_chunks(chunks, vecs)

    return {
        "synced_files": len(sync_res["updated"]),
        "skipped_files": sync_res["skipped"],
        "deleted_docs": len(sync_res["deleted"]),
        "deleted_chunks": deleted_removed,
        "chunks_indexed": indexed,
        "total_chunks": len(store.meta),
        "skipped_errors": skipped_errors,
    }


@app.post("/ask")
def ask(body: AskIn):
    if len(store.meta) == 0:
        raise HTTPException(400, "No documents indexed yet. Run POST /sync-drive first.")

    q = body.query.strip()
    if not q:
        raise HTTPException(400, "Query cannot be empty.")

    q_vec = embed_query(q)
    hits = store.search(q_vec, top_k=body.top_k, min_sim=C.MIN_SIM, filters=body.filters)
    if not hits:
        return {
            "answer": "I could not find that information in the synced Google Drive documents.",
            "sources": [],
            "debug": {"top_score": 0.0, "chunks_used": 0},
        }

    try:
        answer = generate_answer(q, hits)
    except httpx.HTTPError as e:
        raise HTTPException(503, f"LLM service unavailable (is Ollama running?): {e}")

    sources = list(dict.fromkeys(h["file_name"] for h in hits))
    return {
        "answer": answer,
        "sources": sources,
        "debug": {"top_score": hits[0]["score"], "chunks_used": len(hits)},
    }
