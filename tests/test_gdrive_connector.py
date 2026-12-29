"""Unit tests for Google Drive connector incremental sync (no live Google credentials needed)."""
import io
from connectors.gdrive import sync_drive


class _FakeRequest:
    def __init__(self, data: bytes):
        self._data = data

    def execute(self):
        return self._data


class _FakeFilesResource:
    def __init__(self, files_list, payloads):
        self._files_list = files_list
        self._payloads = payloads

    def list(self, **kwargs):
        return _FakeListCall({"files": self._files_list})

    def get_media(self, fileId):
        return _FakeRequest(self._payloads[fileId])

    def export_media(self, fileId, mimeType):
        return _FakeRequest(self._payloads[fileId])


class _FakeListCall:
    def __init__(self, resp):
        self._resp = resp

    def execute(self):
        return self._resp


class _FakeService:
    def __init__(self, files_list, payloads):
        self._res = _FakeFilesResource(files_list, payloads)

    def files(self):
        return self._res


def test_incremental_sync_add_skip_update_delete(tmp_path, monkeypatch):
    # Patch MediaIoBaseDownload to copy bytes directly from _FakeRequest
    def fake_downloader(buf: io.BytesIO, req):
        class _DL:
            def next_chunk(self):
                buf.write(req.execute())
                return None, True
        return _DL()

    monkeypatch.setattr("connectors.gdrive.MediaIoBaseDownload", fake_downloader)

    raw_dir = str(tmp_path / "raw")
    state_path = str(tmp_path / "sync_state.json")

    files_v1 = [
        {"id": "d1", "name": "policy.pdf", "mimeType": "application/pdf", "modifiedTime": "2026-01-01T00:00:00Z"},
        {"id": "d2", "name": "refund_doc", "mimeType": "application/vnd.google-apps.document", "modifiedTime": "2026-01-01T00:00:00Z"},
        {"id": "d3", "name": "ignore.png", "mimeType": "image/png", "modifiedTime": "2026-01-01T00:00:00Z"},
    ]
    payloads = {"d1": b"%PDF-1.4 fake", "d2": b"Refund within 30 days."}

    # 1. Initial sync: 2 added, 0 skipped, png ignored
    r1 = sync_drive("folder1", raw_dir=raw_dir, state_path=state_path, service=_FakeService(files_v1, payloads))
    assert len(r1["updated"]) == 2
    assert r1["skipped"] == 0
    assert r1["deleted"] == []

    # 2. Second sync with no changes: 2 skipped
    r2 = sync_drive("folder1", raw_dir=raw_dir, state_path=state_path, service=_FakeService(files_v1, payloads))
    assert r2["updated"] == []
    assert r2["skipped"] == 2
    assert r2["deleted"] == []

    # 3. Update d2 and delete d1
    files_v2 = [
        {"id": "d2", "name": "refund_doc", "mimeType": "application/vnd.google-apps.document", "modifiedTime": "2026-01-02T00:00:00Z"},
    ]
    r3 = sync_drive("folder1", raw_dir=raw_dir, state_path=state_path, service=_FakeService(files_v2, {"d2": b"Updated refund policy."}))
    assert [u["doc_id"] for u in r3["updated"]] == ["d2"]
    assert r3["deleted"] == ["d1"]
    assert r3["skipped"] == 0
