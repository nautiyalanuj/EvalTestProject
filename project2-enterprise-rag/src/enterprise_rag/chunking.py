from __future__ import annotations

import re
from pathlib import Path

from enterprise_rag.config import CORPUS_DIR
from enterprise_rag.models import ChunkingMode, DocumentChunk


def _parse_doc_file(path: Path) -> tuple[dict[str, str], str]:
    raw = path.read_text(encoding="utf-8")
    meta: dict[str, str] = {
        "doc_id": path.stem.split("_")[0].upper(),
        "title": path.stem,
        "effective_date": "2026-01-01",
        "status": "active",
    }
    lines = raw.splitlines()
    body_start = 0
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            body_start = i + 1
            break
        if ":" in stripped and not stripped.startswith("#"):
            k, v = stripped.split(":", 1)
            meta[k.strip().lower()] = v.strip()
        else:
            body_start = i
            break
    body = "\n".join(lines[body_start:]).strip()
    return meta, body


def chunk_document_structure_aware(path: Path) -> list[DocumentChunk]:
    """
    Document-Intelligence / Structure-Aware chunker:
    - Splits cleanly on `## Section` headings
    - Preserves Markdown tables intact with their column headers
    - Embeds document title, status, and effective_date into chunk metadata
    """
    meta, body = _parse_doc_file(path)
    sections = re.split(r"(?m)^##\s+", body)
    chunks: list[DocumentChunk] = []
    idx = 0
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.splitlines()
        section_name = lines[0].strip() if lines else "Overview"
        content = "\n".join(lines[1:]).strip() if len(lines) > 1 else sec
        if not content:
            continue
        idx += 1
        has_table = bool(re.search(r"(?m)^\|.+\|$", content))
        chunks.append(
            DocumentChunk(
                chunk_id=f"{meta['doc_id']}#c{idx}",
                doc_id=meta["doc_id"],
                doc_title=meta["title"],
                section=section_name,
                effective_date=meta["effective_date"],
                status="superseded" if meta.get("status") == "superseded" else "active",
                has_table=has_table,
                text=f"{meta['title']} — {section_name}\n{content}",
            )
        )
    return chunks


def chunk_document_naive(path: Path, *, chunk_size: int = 210, overlap: int = 25) -> list[DocumentChunk]:
    """
    Naive fixed-character window chunker (baseline for Chunking A/B comparison).
    Intentionally splits mid-sentence and breaks Markdown tables away from headers.
    """
    meta, body = _parse_doc_file(path)
    flat = re.sub(r"\n{2,}", "\n", body).strip()
    chunks: list[DocumentChunk] = []
    start = 0
    idx = 0
    step = max(1, chunk_size - overlap)
    while start < len(flat):
        piece = flat[start : start + chunk_size].strip()
        if piece:
            idx += 1
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{meta['doc_id']}#n{idx}",
                    doc_id=meta["doc_id"],
                    doc_title=meta["title"],
                    section=f"Window {idx}",
                    effective_date=meta["effective_date"],
                    status="superseded" if meta.get("status") == "superseded" else "active",
                    has_table="|" in piece,
                    text=piece,
                )
            )
        if start + chunk_size >= len(flat):
            break
        start += step
    return chunks


def load_corpus_chunks(
    corpus_dir: Path | None = None,
    *,
    chunking_mode: ChunkingMode = "structure",
) -> list[DocumentChunk]:
    directory = corpus_dir or CORPUS_DIR
    files = sorted(directory.glob("*.md"))
    chunks: list[DocumentChunk] = []
    for path in files:
        if chunking_mode == "naive":
            chunks.extend(chunk_document_naive(path))
        else:
            chunks.extend(chunk_document_structure_aware(path))
    return chunks
