from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from config import Config
from capt.preprocessing.document_loader import Document
from capt.preprocessing.chunker import Chunk, TextChunker
from capt.retrieval.embedder import Embedder
from capt.retrieval.vector_store import VectorStore
from capt.retrieval.retriever import Retriever
from capt.generation.llm_client import LLMClient


@dataclass
class RAGResult:
    question: str
    answer: str
    retrieved_chunks: list[Chunk]
    scores: list[float]
    provenance: dict[str, Any] | None = None  # populated by CaPT algorithm later


class RAGPipeline:
    def __init__(self, config: Config) -> None:
        self._config = config
        self._chunker = TextChunker(config.chunk_size, config.chunk_overlap)
        self._embedder = Embedder(config.embed_model)
        self._store = VectorStore()
        self._retriever: Retriever | None = None
        self._llm = LLMClient(config.llm_model, config.llm_base_url, config.llm_api_key)
        self._load_store_if_exists()

    def _load_store_if_exists(self) -> None:
        index_path = self._config.vector_store_path
        meta_path = self._config.metadata_store_path
        if Path(index_path).exists() and Path(meta_path).exists():
            self._store = VectorStore.load(index_path, meta_path)
            self._retriever = Retriever(self._embedder, self._store, self._config.top_k)

    def ingest(self, docs: list[Document]) -> None:
        """Chunk, embed, and store a list of documents."""
        chunks = self._chunker.chunk_all(docs)
        if not chunks:
            return
        texts = [c.text for c in chunks]
        embeddings: np.ndarray = np.zeros((0,), dtype=np.float32)
        batch_size = 64
        batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
        embedded_batches = []
        for batch in tqdm(batches, desc="Embedding chunks"):
            embedded_batches.append(self._embedder.embed(batch))
        embeddings = np.vstack(embedded_batches)
        self._store.add(chunks, embeddings)
        self._store.save(self._config.vector_store_path, self._config.metadata_store_path)
        self._retriever = Retriever(self._embedder, self._store, self._config.top_k)
        print(f"Ingested {len(chunks)} chunks from {len(docs)} documents.")

    def query(self, question: str) -> RAGResult:
        """Retrieve relevant chunks and generate an answer."""
        if self._retriever is None:
            raise RuntimeError("No documents have been ingested. Run ingest() first.")
        results = self._retriever.retrieve(question)
        chunks = [c for c, _ in results]
        scores = [s for _, s in results]
        answer = self._llm.generate(question, chunks)
        return RAGResult(
            question=question,
            answer=answer,
            retrieved_chunks=chunks,
            scores=scores,
            provenance=None,
        )
