from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from .document_loader import Document

_SENTENCE_BOUNDARY_TOLERANCE = 50
_SENTENCE_END_CHARS = frozenset(".!?\n")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source: str
    text: str
    start_char: int
    end_char: int
    metadata: dict[str, Any] = field(default_factory=dict)


class TextChunker:
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _find_boundary(self, text: str, pos: int) -> int:
        """Advance pos up to tolerance to land on a sentence boundary."""
        limit = min(pos + _SENTENCE_BOUNDARY_TOLERANCE, len(text))
        for i in range(pos, limit):
            if text[i] in _SENTENCE_END_CHARS:
                return i + 1
        return pos

    def chunk(self, doc: Document) -> list[Chunk]:
        text = doc.text
        chunks: list[Chunk] = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            if end < len(text):
                end = self._find_boundary(text, end)
            end = min(end, len(text))
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    Chunk(
                        chunk_id=str(uuid.uuid4()),
                        doc_id=doc.doc_id,
                        source=doc.source,
                        text=chunk_text,
                        start_char=start,
                        end_char=end,
                        metadata={**doc.metadata},
                    )
                )
            if end >= len(text):
                break
            start = end - self.chunk_overlap
        return chunks

    def chunk_all(self, docs: list[Document]) -> list[Chunk]:
        """Chunk all documents and return a flat list of Chunks."""
        chunks: list[Chunk] = []
        for doc in docs:
            chunks.extend(self.chunk(doc))
        return chunks
