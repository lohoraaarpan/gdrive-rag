"""FAISS vector store with persistence, incremental delete/upsert, and metadata filtering."""
import json
import os
import faiss
import numpy as np
import config as C

INDEX_PATH = os.path.join(C.DATA_DIR, "index.faiss")
META_PATH = os.path.join(C.DATA_DIR, "chunks_meta.json")
VECS_PATH = os.path.join(C.DATA_DIR, "vectors.npy")


class VectorStore:
    def __init__(self, data_dir: str = C.DATA_DIR):
        self.data_dir = data_dir
        self.index_path = os.path.join(data_dir, "index.faiss")
        self.meta_path = os.path.join(data_dir, "chunks_meta.json")
        self.vecs_path = os.path.join(data_dir, "vectors.npy")
        self.meta: list[dict] = []
        self.vectors: np.ndarray | None = None
        self.index: faiss.IndexFlatIP | None = None
        self._load()

    def _load(self) -> None:
        if os.path.exists(self.meta_path) and os.path.exists(self.vecs_path):
            with open(self.meta_path, encoding="utf-8") as f:
                self.meta = json.load(f)
            self.vectors = np.load(self.vecs_path).astype("float32")
            if os.path.exists(self.index_path):
                self.index = faiss.read_index(self.index_path)
            elif len(self.meta) > 0:
                self._rebuild_index()

    def _rebuild_index(self) -> None:
        if self.vectors is None or len(self.meta) == 0:
            self.index = None
            return
        dim = self.vectors.shape[1]
        idx = faiss.IndexFlatIP(dim)
        idx.add(self.vectors)
        self.index = idx

    def _save(self) -> None:
        os.makedirs(self.data_dir, exist_ok=True)
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.meta, f, indent=2)
        if self.vectors is not None and len(self.meta) > 0:
            np.save(self.vecs_path, self.vectors)
            faiss.write_index(self.index, self.index_path)
        else:
            for p in (self.vecs_path, self.index_path):
                if os.path.exists(p):
                    os.remove(p)

    def delete_docs(self, doc_ids: list[str]) -> int:
        """Remove all chunks belonging to doc_ids and rebuild the FAISS index."""
        if not doc_ids or not self.meta:
            return 0
        drop = set(doc_ids)
        keep_idx = [i for i, m in enumerate(self.meta) if m.get("doc_id") not in drop]
        removed = len(self.meta) - len(keep_idx)
        if removed == 0:
            return 0
        self.meta = [self.meta[i] for i in keep_idx]
        self.vectors = self.vectors[keep_idx] if keep_idx and self.vectors is not None else None
        self._rebuild_index()
        self._save()
        return removed

    def upsert_chunks(self, chunks: list[dict], vectors: np.ndarray) -> int:
        """Replace chunks for any updated doc_ids and add new vectors."""
        if not chunks:
            return 0
        updated_doc_ids = list({c["doc_id"] for c in chunks})
        self.delete_docs(updated_doc_ids)

        vecs = np.asarray(vectors, dtype="float32")
        if self.vectors is None or len(self.meta) == 0:
            self.meta = list(chunks)
            self.vectors = vecs
        else:
            self.meta.extend(chunks)
            self.vectors = np.vstack([self.vectors, vecs])

        self._rebuild_index()
        self._save()
        return len(chunks)

    def search(
        self,
        query_vec: np.ndarray | tuple[float, ...],
        top_k: int = C.TOP_K,
        min_sim: float = C.MIN_SIM,
        filters: dict | None = None,
    ) -> list[dict]:
        """Search FAISS index with optional metadata filters (file_name, folder_path, doc_id)."""
        if self.index is None or len(self.meta) == 0:
            return []

        q = np.asarray(query_vec, dtype="float32").reshape(1, -1)
        fetch_k = len(self.meta) if filters else min(top_k, len(self.meta))
        scores, indices = self.index.search(q, fetch_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            item = self.meta[int(idx)]
            if filters and any(item.get(k) != v for k, v in filters.items() if v is not None):
                continue
            if float(score) < min_sim:
                continue
            results.append({**item, "score": round(float(score), 4)})
            if len(results) >= top_k:
                break
        return results
