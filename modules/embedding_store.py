"""
embedding_store.py
FAISS-backed semantic search.

Uses shared model singleton — no duplicate loading.
Supports save/load for query caching.
Cache metadata is stored as JSON (not pickle) for safety.
"""

import faiss  # type: ignore
import json
import hashlib
import logging
import os

import numpy as np

from modules.config       import CFG
from modules.shared_model import encode

logger = logging.getLogger(__name__)


class EmbeddingStore:
    """FAISS index + document metadata for semantic search with disk caching."""

    def __init__(self) -> None:
        self.dimension = CFG.EMBEDDING_DIM
        self.index     = faiss.IndexFlatIP(self.dimension)  # cosine on normalised vecs
        self.metadata: list[dict] = []

    # ── Index operations ──────────────────────────────────────

    def add_documents(self, docs: list[dict]) -> None:
        """Embed and index a list of documents."""
        if not docs:
            return
        texts      = [doc["content"] for doc in docs]
        embeddings = encode(texts, normalize=True)
        self.index.add(embeddings)
        self.metadata.extend(docs)

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """Return the *top_k* most similar documents to *query*."""
        if self.index.ntotal == 0:
            return []
        top_k           = min(top_k, self.index.ntotal)
        query_emb       = encode([query], normalize=True)
        scores, indices = self.index.search(query_emb, top_k)

        results: list[dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.metadata):
                doc = dict(self.metadata[idx])
                doc["relevance_score"] = float(score)
                results.append(doc)
        return results

    # ── Disk cache (JSON metadata — no pickle) ────────────────

    @staticmethod
    def _cache_key(query: str) -> str:
        """SHA-256-based cache key (16 hex chars)."""
        return hashlib.sha256(query.lower().strip().encode()).hexdigest()[:16]

    def save(self, cache_dir: str, query: str) -> None:
        """Persist FAISS index + JSON metadata to disk."""
        os.makedirs(cache_dir, exist_ok=True)
        key  = self._cache_key(query)
        base = os.path.join(cache_dir, key)

        faiss.write_index(self.index, base + ".faiss")

        # Serialise metadata as JSON (safe, human-readable)
        serialisable = []
        for doc in self.metadata:
            clean = {k: v for k, v in doc.items() if isinstance(v, (str, int, float, bool, type(None), list))}
            serialisable.append(clean)

        with open(base + ".meta.json", "w", encoding="utf-8") as f:
            json.dump(serialisable, f, ensure_ascii=False)

        logger.info("Cache saved: %s (%d docs)", base, len(self.metadata))

    def load(self, cache_dir: str, query: str) -> bool:
        """Load FAISS index + JSON metadata from disk. Returns True on success."""
        key  = self._cache_key(query)
        base = os.path.join(cache_dir, key)
        try:
            self.index = faiss.read_index(base + ".faiss")
            with open(base + ".meta.json", "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
            logger.info("Cache loaded: %s (%d docs)", base, len(self.metadata))
            return True
        except FileNotFoundError:
            return False
        except Exception as exc:
            logger.warning("Cache load failed: %s", exc)
            return False

    @property
    def size(self) -> int:
        """Number of indexed documents."""
        return self.index.ntotal