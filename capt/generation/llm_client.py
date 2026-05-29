from __future__ import annotations

from capt.preprocessing.chunker import Chunk


_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using only the provided "
    "context chunks. Each chunk is labelled [Source N]. When you use information from "
    "a chunk, cite it as [Source N] in your answer."
)


class LLMClient:
    def __init__(self, model: str, base_url: str, api_key: str) -> None:
        from openai import OpenAI

        self._model = model
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def _build_context(self, chunks: list[Chunk]) -> str:
        parts = []
        for i, chunk in enumerate(chunks, start=1):
            parts.append(f"[Source {i}] (from: {chunk.source})\n{chunk.text}")
        return "\n\n".join(parts)

    def generate(self, query: str, chunks: list[Chunk]) -> str:
        """Generate an answer grounded in the provided chunks."""
        context = self._build_context(chunks)
        user_message = f"Context:\n{context}\n\nQuestion: {query}"
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        )
        return response.choices[0].message.content or ""
