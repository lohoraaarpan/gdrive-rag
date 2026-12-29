"""Batched SentenceTransformers embedding layer with LRU query caching."""
import hashlib
import os
import re
from functools import lru_cache
import numpy as np
import config as C

_model = None
FAKE_DIM = 384


def _fake_embed(text: str) -> np.ndarray:
    v = np.zeros(FAKE_DIM, dtype="float32")
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % FAKE_DIM] += 1.0
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(C.EMBED_MODEL)
    return _model


def embed_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Return L2-normalized float32 embeddings of shape (len(texts), dim)."""
    if not texts:
        return np.zeros((0, FAKE_DIM), dtype="float32")

    if os.getenv("FAKE_EMBEDDINGS", "0") == "1":
        return np.stack([_fake_embed(t) for t in texts]).astype("float32")

    model = _get_model()
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vecs, dtype="float32")


@lru_cache(maxsize=256)
def embed_query(query: str) -> tuple[float, ...]:
    """Cached L2-normalized query embedding (returned as tuple for hashability)."""
    vec = embed_texts([query.strip()])[0]
    return tuple(float(x) for x in vec)
