# gdrive-rag — Personal ChatGPT over Google Drive

A production-structured RAG (Retrieval-Augmented Generation) platform that connects to Google Drive, incrementally syncs PDFs, Google Docs, and text files across nested folders, generates batched `SentenceTransformers` embeddings, stores vectors in **FAISS** with metadata filtering, and answers questions grounded in your documents via **FastAPI** and **Ollama**.

**Demo Video:** [`demo.mp4`](./demo.mp4) (1m 52s captioned walkthrough covering architecture, incremental Drive sync, edge-case handling, live Q&A, and tests)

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

### Sample Queries & Live Outputs (`Nimbus_RAG_Test`)

1. **In-scope (`What is our refund policy?`)** — *ignores prompt injection in `Supplier_Email.txt`*:
   ```json
   {
     "answer": "Our refund policy is as follows:\n\n* Customers may request a refund within 30 days of delivery (POL-REF-002. Version 1.0. Effective 1 January 2024).\n* Items must be unused and in original packaging.\n* Perishable goods and gift cards are not refundable.\n* Approved refunds are paid to the original payment method within 7 working days.\n* Restocking fee: 5 percent.\n\nSource: Refund_Policy_2024.pdf | Archive | p.1",
     "sources": ["Refund_Policy_2024.pdf", "Refund_Policy.pdf", "Supplier_Email.txt"],
     "debug": {"top_score": 0.4944, "chunks_used": 3}
   }
   ```

2. **In-scope (`What are our company policies on compliance?`)**:
   ```json
   {
     "answer": "According to the Compliance Policy document (p.1), the company policies on compliance are as follows:\n\n* Employees must declare any gift worth more than INR 2,000 within 5 working days.\n* Data retention: Customer invoices are retained for 8 years; CCTV footage is retained for 30 days.\n* Reporting: Report suspected violations to the Compliance Officer or the anonymous ethics mailbox. Retaliation is prohibited.\n* Training: All staff complete compliance training every year by 30 June.\n\nSource: Compliance_Policy.docx | Policies | p.1",
     "sources": ["Employee_Handbook.pdf", "Compliance_Policy.docx"],
     "debug": {"top_score": 0.3711, "chunks_used": 2}
   }
   ```

3. **In-scope (`How many earned leaves does an intern get?`)**:
   ```json
   {
     "answer": "According to the Leave Policy, an intern is entitled to 6 earned leaves. (Source: [Leave_Policy.docx | HR | p.1])",
     "sources": ["Leave_Policy.docx"],
     "debug": {"top_score": 0.6013, "chunks_used": 1}
   }
   ```

4. **Out-of-scope (`What is our stock option policy?`)** — *gated below `MIN_SIM`*:
   ```json
   {
     "answer": "I could not find that information in the synced Google Drive documents.",
     "sources": [],
     "debug": {"top_score": 0.0, "chunks_used": 0}
   }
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
