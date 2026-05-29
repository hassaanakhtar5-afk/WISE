from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class Config:
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 5
    embed_model: str = "all-MiniLM-L6-v2"
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str = field(
        default_factory=lambda: os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    )
    llm_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    vector_store_path: str = "data/vector_store.index"
    metadata_store_path: str = "data/metadata.json"
