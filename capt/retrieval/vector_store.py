from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from capt.preprocessing.chunker import Chunk


class VectorStore:
    def __init__(self, dim: int | None = None) -> None:
        self._dim = dim
        self._index: faiss.IndexFlatIP | None = None
        self._chunks: list[Chunk] = []

    def _init_index(self, dim: int) -> None:
        self._dim = dim
        self._index = faiss.IndexFlatIP(dim)  # inner-product on normalised vecs = cosine

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        """Add chunks and their embeddings to the store."""
        if self._index is None:
            self._init_index(embeddings.shape[1])
        self._index.add(embeddings.astype(np.float32))
        self._chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        """Return top-k (chunk, score) pairs for a query embedding."""
        if self._index is None or len(self._chunks) == 0:
            return []
        q = query_embedding.astype(np.float32).reshape(1, -1)
        k = min(k, len(self._chunks))
        scores, indices = self._index.search(q, k)
        results: list[tuple[Chunk, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append((self._chunks[idx], float(score)))
        return results

    def save(self, index_path: str, metadata_path: str) -> None:
        """Persist FAISS index and chunk metadata to disk."""
        if self._index is None:
            raise RuntimeError("Nothing to save — store is empty.")
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, index_path)
        serialised: list[dict[str, Any]] = [
            dataclasses.asdict(c) for c in self._chunks
        ]
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump({"dim": self._dim, "chunks": serialised}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, index_path: str, metadata_path: str) -> "VectorStore":
        """Load a persisted VectorStore from disk."""
        store = cls()
        store._index = faiss.read_index(index_path)
        with open(metadata_path, encoding="utf-8") as f:
            data = json.load(f)
        store._dim = data["dim"]
        store._chunks = [Chunk(**c) for c in data["chunks"]]
        return store
