"""CLI: load documents from a directory, chunk, embed, and store them."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import Config
from capt.preprocessing.document_loader import load_directory
from capt.pipeline import RAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into the RAG vector store.")
    parser.add_argument("--docs", required=True, help="Path to directory containing documents.")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    args = parser.parse_args()

    cfg = Config(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
    docs = load_directory(args.docs)
    if not docs:
        print(f"No .txt or .pdf files found in {args.docs}")
        return
    print(f"Loaded {len(docs)} document(s) from {args.docs}")
    pipeline = RAGPipeline(cfg)
    pipeline.ingest(docs)


if __name__ == "__main__":
    main()
