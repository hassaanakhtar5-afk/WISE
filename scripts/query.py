"""CLI: query the RAG pipeline and print the answer with source provenance."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import Config
from capt.pipeline import RAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the RAG pipeline.")
    parser.add_argument("--question", required=True, help="Question to ask.")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    cfg = Config(top_k=args.top_k)
    pipeline = RAGPipeline(cfg)
    result = pipeline.query(args.question)

    print("\n=== Answer ===")
    print(result.answer)
    print("\n=== Retrieved Sources ===")
    for i, (chunk, score) in enumerate(zip(result.retrieved_chunks, result.scores), start=1):
        print(f"[Source {i}] score={score:.4f}  file={chunk.source}  chars={chunk.start_char}-{chunk.end_char}")
        print(f"  {chunk.text[:120].replace(chr(10), ' ')}...")

    if result.provenance:
        print("\n=== CaPT Provenance ===")
        for k, v in result.provenance.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
