import re
import uuid
from pathlib import Path
from pydantic import BaseModel
from pypdf import PdfReader


class DocumentChunk(BaseModel):
    """Represents one searchable piece of a document with its source label."""

    chunk_id: str
    text: str
    source: str
    section: str
    chunk_index: int


def _split_long_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Splits a long section or page into smaller pieces with overlap without cutting words."""
    if len(text) <= chunk_size:
        return [text]

    pieces: list[str] = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        if end < len(text):
            split_at = text.rfind("\n", start, end)
            if split_at <= start:
                split_at = text.rfind(" ", start, end)
            if split_at > start:
                end = split_at

        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)

        if end >= len(text):
            break

        start = max(end - chunk_overlap, start + 1)

    return pieces


def _clean_pdf_text(raw_text: str) -> str:
    """Fixes broken hyphenated line-wraps and normalizes messy PDF table newlines."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", raw_text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    # Turn single line-wraps inside narrow PDF table columns into spaces
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()

def chunk_markdown_file(
    file_path: Path,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Reads a Markdown file, groups lines by '##' section headers, and builds DocumentChunks."""
    raw_text = file_path.read_text(encoding="utf-8")
    source_name = file_path.name

    sections: list[tuple[str, str]] = []
    current_section = "General Overview"
    buffer: list[str] = []

    for line in raw_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# ") and not stripped.startswith("## "):
            continue
        elif stripped.startswith("## "):
            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append((current_section, body))
                buffer = []
            current_section = stripped.removeprefix("## ").strip()
        else:
            buffer.append(line)

    if buffer:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((current_section, body))

    chunks: list[DocumentChunk] = []
    for section_title, section_body in sections:
        sub_pieces = _split_long_text(section_body, chunk_size, chunk_overlap)
        for idx, piece in enumerate(sub_pieces):
            enriched_text = f"[{section_title}]\n{piece}"
            deterministic_id = str(
                uuid.uuid5(uuid.NAMESPACE_DNS, f"{source_name}:{section_title}:{idx}")
            )
            chunks.append(
                DocumentChunk(
                    chunk_id=deterministic_id,
                    text=enriched_text,
                    source=source_name,
                    section=section_title,
                    chunk_index=idx,
                )
            )

    return chunks


def chunk_pdf_file(
    file_path: Path,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Extracts text page-by-page from a PDF using pypdf and builds labeled DocumentChunks."""
    reader = PdfReader(str(file_path))
    source_name = file_path.name
    chunks: list[DocumentChunk] = []

    for page_num, page in enumerate(reader.pages, start=1):
        extracted = page.extract_text() or ""
        cleaned = _clean_pdf_text(extracted)
        if not cleaned:
            continue

        page_label = f"Page {page_num}"
        sub_pieces = _split_long_text(cleaned, chunk_size, chunk_overlap)

        for idx, piece in enumerate(sub_pieces):
            enriched_text = f"[{source_name} - {page_label}]\n{piece}"
            deterministic_id = str(
                uuid.uuid5(uuid.NAMESPACE_DNS, f"{source_name}:{page_label}:{idx}")
            )
            chunks.append(
                DocumentChunk(
                    chunk_id=deterministic_id,
                    text=enriched_text,
                    source=source_name,
                    section=page_label,
                    chunk_index=idx,
                )
            )

    if not chunks:
        raise ValueError(
            f"No extractable text found in '{source_name}'. It may be a scanned image PDF."
        )

    return chunks


def chunk_file(
    file_path: Path,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Routes .md or .pdf files to the right parser automatically."""
    suffix = file_path.suffix.lower()
    if suffix == ".md":
        return chunk_markdown_file(file_path, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if suffix == ".pdf":
        return chunk_pdf_file(file_path, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    raise ValueError(f"Unsupported file type '{suffix}'. Only .md and .pdf are supported.")