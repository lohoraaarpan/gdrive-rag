"""Google Drive connector: auth (Service Account or OAuth), file listing, download/export, and incremental sync."""
import io
import json
import os
from google.auth.transport.requests import Request
from google.oauth2 import service_account
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
import config as C

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

FOLDER_MIME = "application/vnd.google-apps.folder"

SUPPORTED_MIMES = {
    "application/pdf": ".pdf",
    "application/vnd.google-apps.document": ".txt",  # exported as text/plain
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "text/plain": ".txt",
}


def get_drive_service():
    """Authenticate via Service Account (preferred) or OAuth 2.0 fallback."""
    if os.path.exists(C.GDRIVE_CREDENTIALS_PATH):
        creds = service_account.Credentials.from_service_account_file(
            C.GDRIVE_CREDENTIALS_PATH, scopes=SCOPES
        )
        return build("drive", "v3", credentials=creds)

    creds = None
    if os.path.exists(C.GDRIVE_TOKEN_PATH):
        creds = Credentials.from_authorized_user_file(C.GDRIVE_TOKEN_PATH, SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        elif os.path.exists(C.GDRIVE_OAUTH_CLIENT_PATH):
            flow = InstalledAppFlow.from_client_secrets_file(C.GDRIVE_OAUTH_CLIENT_PATH, SCOPES)
            creds = flow.run_local_server(port=0)
        else:
            raise FileNotFoundError(
                f"No Google Drive credentials found. Place a Service Account key at "
                f"'{C.GDRIVE_CREDENTIALS_PATH}' or OAuth client JSON at '{C.GDRIVE_OAUTH_CLIENT_PATH}'."
            )
        with open(C.GDRIVE_TOKEN_PATH, "w", encoding="utf-8") as f:
            f.write(creds.to_json())
    return build("drive", "v3", credentials=creds)


def list_drive_files(service, folder_id: str, folder_path: str = "") -> list[dict]:
    """Recursively list supported files (PDF, Google Docs, TXT) inside a Google Drive folder."""
    if not folder_id:
        raise ValueError("folder_id is required (set GDRIVE_FOLDER_ID or pass folder_id)")

    files = []
    page_token = None
    query = f"'{folder_id}' in parents and trashed = false"
    while True:
        resp = (
            service.files()
            .list(
                q=query,
                fields="nextPageToken, files(id, name, mimeType, modifiedTime, md5Checksum)",
                pageToken=page_token,
                pageSize=100,
            )
            .execute()
        )
        for f in resp.get("files", []):
            mime = f.get("mimeType")
            if mime == FOLDER_MIME:
                sub_path = f"{folder_path}/{f['name']}" if folder_path else f["name"]
                files.extend(list_drive_files(service, f["id"], folder_path=sub_path))
            elif mime in SUPPORTED_MIMES:
                files.append({**f, "folder_path": folder_path})
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return files


def download_file(service, file_meta: dict, dest_dir: str = C.RAW_DIR) -> str:
    """Download a PDF/TXT or export a Google Doc to dest_dir; return local path."""
    os.makedirs(dest_dir, exist_ok=True)
    doc_id = file_meta["id"]
    mime = file_meta["mimeType"]
    ext = SUPPORTED_MIMES[mime]
    out_path = os.path.join(dest_dir, f"{doc_id}{ext}")

    if mime == "application/vnd.google-apps.document":
        request = service.files().export_media(fileId=doc_id, mimeType="text/plain")
    else:
        request = service.files().get_media(fileId=doc_id)

    buf = io.BytesIO()
    downloader = MediaIoBaseDownload(buf, request)
    done = False
    while not done:
        _, done = downloader.next_chunk()

    with open(out_path, "wb") as f:
        f.write(buf.getvalue())
    return out_path


def _load_state(state_path: str) -> dict:
    if os.path.exists(state_path):
        with open(state_path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_state(state_path: str, state: dict) -> None:
    os.makedirs(os.path.dirname(state_path) or ".", exist_ok=True)
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def sync_drive(
    folder_id: str | None = None,
    raw_dir: str = C.RAW_DIR,
    state_path: str = C.SYNC_STATE_PATH,
    service=None,
) -> dict:
    """Incrementally sync a Google Drive folder using modifiedTime tracking.

    Returns {"updated": [...], "deleted": [...], "skipped": int}.
    """
    fid = folder_id or C.GDRIVE_FOLDER_ID
    svc = service or get_drive_service()
    remote_files = list_drive_files(svc, fid)
    state = _load_state(state_path)

    updated = []
    skipped = 0
    current_ids = set()

    for fm in remote_files:
        doc_id = fm["id"]
        current_ids.add(doc_id)
        prev = state.get(doc_id)
        if prev and prev.get("modifiedTime") == fm.get("modifiedTime") and os.path.exists(prev.get("local_path", "")):
            skipped += 1
            continue

        local_path = download_file(svc, fm, dest_dir=raw_dir)
        entry = {
            "doc_id": doc_id,
            "file_name": fm["name"],
            "folder_path": fm.get("folder_path", ""),
            "mime_type": fm["mimeType"],
            "modifiedTime": fm.get("modifiedTime"),
            "local_path": local_path,
            "source": "gdrive",
        }
        state[doc_id] = entry
        updated.append(entry)

    deleted = []
    for doc_id in list(state.keys()):
        if doc_id not in current_ids:
            old_path = state[doc_id].get("local_path")
            if old_path and os.path.exists(old_path):
                os.remove(old_path)
            del state[doc_id]
            deleted.append(doc_id)

    _save_state(state_path, state)
    return {"updated": updated, "deleted": deleted, "skipped": skipped}
