from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Document:
    doc_id: str
    source: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def load_text_file(path: str | Path) -> Document:
    """Load a plain-text file as a single Document."""
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    return Document(
        doc_id=str(uuid.uuid4()),
        source=str(path),
        text=text,
        metadata={"filename": path.name, "filetype": "txt"},
    )


def load_pdf_file(path: str | Path) -> list[Document]:
    """Load a PDF file, returning one Document per page."""
    import fitz  # PyMuPDF

    path = Path(path)
    docs: list[Document] = []
    with fitz.open(str(path)) as pdf:
        for page_num, page in enumerate(pdf, start=1):
            text = page.get_text()
            if text.strip():
                docs.append(
                    Document(
                        doc_id=str(uuid.uuid4()),
                        source=str(path),
                        text=text,
                        metadata={
                            "filename": path.name,
                            "filetype": "pdf",
                            "page": page_num,
                        },
                    )
                )
    return docs


def load_directory(dir_path: str | Path) -> list[Document]:
    """Recursively load all .txt and .pdf files from a directory."""
    dir_path = Path(dir_path)
    docs: list[Document] = []
    for file_path in sorted(dir_path.rglob("*")):
        if file_path.suffix.lower() == ".txt":
            docs.append(load_text_file(file_path))
        elif file_path.suffix.lower() == ".pdf":
            docs.extend(load_pdf_file(file_path))
    return docs
