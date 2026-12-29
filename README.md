# gdrive-rag — Personal ChatGPT over Google Drive

A RAG (Retrieval-Augmented Generation) pipeline that connects to Google Drive, syncs PDFs, Google Docs, and text files, chunks and embeds them, and answers user questions grounded in your Drive documents.

---

## Project Architecture

```text
gdrive-rag/
├── connectors/     # Google Drive auth, listing, download/export, incremental sync (Done)
├── processing/     # Text extraction, normalization, and chunking (Next)
├── embedding/      # Batched SentenceTransformers embeddings (Planned)
├── search/         # FAISS / OpenSearch vector store + metadata filtering (Planned)
├── api/            # FastAPI endpoints: POST /sync-drive, POST /ask (Planned)
├── tests/          # Unit tests
├── config.py       # Environment-based configuration
└── requirements.txt
```

---

## What Is Implemented So Far

### 1. Configuration & Setup (`config.py`, `requirements.txt`)
- Environment-driven settings via `.env` (`python-dotenv`): Drive credentials/folder ID, chunking parameters, embedding model, and LLM settings.

### 2. Google Drive Connector (`connectors/gdrive.py`)
- **Authentication (`get_drive_service`)**: Supports both **Service Account** (`credentials.json`, preferred for backend APIs) and **OAuth 2.0** (`oauth_credentials.json` → `token.json`).
- **File Discovery (`list_drive_files`)**: Paginated listing of supported files in a Drive folder (`application/pdf`, `application/vnd.google-apps.document`, `text/plain`).
- **Download & Export (`download_file`)**: Exports native Google Docs to `text/plain` and downloads PDFs/TXT files via `MediaIoBaseDownload` into `data/raw/`.
- **Incremental Sync (`sync_drive`)**: Tracks `modifiedTime` per `doc_id` in `data/sync_state.json` so unchanged files are skipped, modified files are re-downloaded, and deleted files are cleaned up.

---

## Local Setup

1. **Clone & create virtual environment**:
   ```bash
   git clone https://github.com/lohoraaarpan/gdrive-rag.git
   cd gdrive-rag
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure Google Drive credentials**:
   - **Service Account**: Enable the Google Drive API in Google Cloud Console, create a Service Account key (`credentials.json`), place it in the repo root, and share your Drive folder with the service account email.
   - Create `.env` in the repo root:
     ```env
     GDRIVE_CREDENTIALS_PATH=credentials.json
     GDRIVE_FOLDER_ID=your_drive_folder_id
     ```

3. **Run tests**:
   ```bash
   python -m pytest -v tests/test_gdrive_connector.py
   ```
