from __future__ import annotations

from capt.preprocessing.chunker import Chunk
from .embedder import Embedder
from .vector_store import VectorStore


class Retriever:
    def __init__(self, embedder: Embedder, vector_store: VectorStore, top_k: int = 5) -> None:
        self._embedder = embedder
        self._store = vector_store
        self._top_k = top_k

    def retrieve(self, query: str) -> list[tuple[Chunk, float]]:
        """Embed the query and return top-k (chunk, score) pairs."""
        q_emb = self._embedder.embed_query(query)
        return self._store.search(q_emb, self._top_k)
