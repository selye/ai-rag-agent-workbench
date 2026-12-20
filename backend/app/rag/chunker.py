from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pypdf import PdfReader


@dataclass
class TextChunk:
    chunk_id: str
    doc_name: str
    chunk_index: int
    content: str
    section: str


def extract_text(filename: str, raw_bytes: bytes) -> str:
    """Parse .txt, .md, or .pdf files into plain text."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip()
    return raw_bytes.decode("utf-8", errors="ignore").strip()


def chunk_text(
    text: str,
    doc_name: str,
    chunk_size: int = 400,
    chunk_overlap: int = 80,
) -> list[TextChunk]:
    """
    Split text by paragraphs/headings first, then apply sliding-window overlap.
    Preserving headings improves RAG retrieval accuracy and citation readability.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[TextChunk] = []
    current_section = "正文"
    buffer = ""
    chunk_index = 0

    def flush(content: str) -> None:
        nonlocal chunk_index
        cleaned = content.strip()
        if not cleaned:
            return
        chunks.append(
            TextChunk(
                chunk_id=f"{doc_name}::chunk_{chunk_index}",
                doc_name=doc_name,
                chunk_index=chunk_index,
                content=cleaned,
                section=current_section,
            )
        )
        chunk_index += 1

    for para in paragraphs:
        if para.startswith("#"):
            if buffer:
                flush(buffer)
                buffer = ""
            current_section = para.splitlines()[0].lstrip("#").strip()

        if len(buffer) + len(para) + 2 <= chunk_size:
            buffer = f"{buffer}\n\n{para}".strip() if buffer else para
        else:
            if buffer:
                flush(buffer)
                overlap_tail = buffer[-chunk_overlap:] if chunk_overlap > 0 else ""
                buffer = f"{overlap_tail}\n{para}".strip()
            else:
                # Single paragraph exceeds chunk_size: slice with overlap
                start = 0
                step = max(1, chunk_size - chunk_overlap)
                while start < len(para):
                    flush(para[start : start + chunk_size])
                    start += step
                buffer = ""

    if buffer:
        flush(buffer)

    return chunks
