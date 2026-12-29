# gdrive-rag — Personal ChatGPT over Google Drive

A production-structured RAG (Retrieval-Augmented Generation) platform that connects to Google Drive, incrementally syncs PDFs, Google Docs, and text files across nested folders, generates batched `SentenceTransformers` embeddings, stores vectors in **FAISS** with metadata filtering, and answers questions grounded in your documents via **FastAPI** and **Ollama**.

---

## Architecture

```text
gdrive-rag/
├── connectors/
│   └── gdrive.py          # Service Account / OAuth2, recursive folder listing, incremental sync
├── processing/
│   ├── extractor.py       # PyMuPDF PDF extraction, Latin-1 fallback, text normalization
│   └── chunker.py         # Sentence-aware overlapping chunks + graceful edge-case skipping
├── embedding/
│   └── embedder.py        # Batched SentenceTransformers (all-MiniLM-L6-v2) + LRU query cache
├── search/
│   └── vector_store.py    # Persisted FAISS IndexFlatIP + upsert/delete + metadata filtering
├── api/
│   ├── llm.py             # Grounded Ollama chat generation
│   └── main.py            # FastAPI endpoints: POST /sync-drive, POST /ask, GET /health
├── tests/                 # Unit & API integration tests (pytest)
├── config.py              # Environment-based configuration
├── Dockerfile
└── requirements.txt
```

---

## Local Setup

### 1. Prerequisites
- **Python 3.10+**
- **Ollama** running locally with `llama3.2:3b`:
  ```bash
  ollama pull llama3.2:3b
  ollama serve
  ```

### 2. Install Dependencies
```bash
git clone https://github.com/lohoraaarpan/gdrive-rag.git
cd gdrive-rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure Google Drive Credentials
1. Enable **Google Drive API** in Google Cloud Console and create a **Service Account** JSON key saved as `credentials.json` in the repo root.
2. Share your target Google Drive folder (Viewer access) with the service account's `client_email`.
3. Create `.env` in the repo root:
   ```env
   GDRIVE_CREDENTIALS_PATH=credentials.json
   GDRIVE_FOLDER_ID=your_drive_folder_id
   ```

### 4. Run the API Server
```bash
uvicorn api.main:app --reload
```
Interactive Swagger docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## API Usage & Sample Queries

### 1. Sync Google Drive (`POST /sync-drive`)
```bash
curl -X POST http://127.0.0.1:8000/sync-drive \
  -H "Content-Type: application/json" \
  -d '{}'
```
Sample response:
```json
{
  "synced_files": 10,
  "skipped_files": 0,
  "deleted_docs": 0,
  "deleted_chunks": 0,
  "chunks_indexed": 37,
  "total_chunks": 37,
  "skipped_errors": [
    {"doc_id": "...", "file_name": "Corrupt_Report.pdf", "error": "Failed to open PDF ..."}
  ]
}
```
Running `POST /sync-drive` again skips unchanged files (`skipped_files: 10`, `chunks_indexed: 0`), and updates/deletes only changed or removed documents.

### 2. Ask a Question (`POST /ask`)
```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What is our refund policy?"}'
```
Optional metadata filtering (e.g., restrict to a Drive subfolder or file):
```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "How many earned leaves does an intern get?", "filters": {"folder_path": "HR"}}'
```

---

## Running with Docker (Bonus)
```bash
docker build -t gdrive-rag .
docker run -p 8000:8000 --env-file .env \
  -v $(pwd)/credentials.json:/app/credentials.json:ro \
  -e OLLAMA_URL=http://host.docker.internal:11434 \
  gdrive-rag
```

---

## Tests
```bash
python -m pytest -v tests/
```
All 9 unit and API integration tests cover:
- Recursive Google Drive listing & incremental sync (add, skip, update, delete)
- PDF/TXT extraction, Latin-1 fallback, corrupt/locked/empty file skipping, and chunk overlap
- Batched embeddings, LRU query cache, FAISS persistence, metadata filtering, and `/sync-drive` + `/ask` endpoints
