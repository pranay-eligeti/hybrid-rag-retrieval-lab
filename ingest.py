"""Document ingestion and page-aware chunking.

Supported inputs: PDF (real page numbers via pypdf), Markdown/plain text
(form-feed characters separate pages; otherwise the file is one page) and the
JSON page format used by the bundled handbook. A chunk never crosses a page
boundary, so every retrieved chunk maps to exactly one citable page.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

from rag import Page

MAX_FILE_BYTES = 20 * 1024 * 1024
TEXT_SUFFIXES = {".txt", ".md"}
SUFFIXES = TEXT_SUFFIXES | {".pdf", ".json"}
DEFAULT_MAX_WORDS = 120  # keeps a chunk comfortably under MiniLM's 256-token limit
DEFAULT_OVERLAP_WORDS = 30


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    page_id: str
    title: str
    text: str

    def as_unit(self) -> Page:
        """View a chunk as a retrieval unit keyed by its chunk ID."""
        return Page(self.chunk_id, self.title, self.text)


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "document"


def _read_pdf(path: Path) -> list[str]:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise ValueError(f"{path.name}: encrypted PDFs are not supported")
        return [page.extract_text() or "" for page in reader.pages]
    except PyPdfError as exc:
        raise ValueError(f"{path.name}: unreadable PDF ({exc})") from exc


def load_document(path: Path) -> list[Page]:
    """Return the non-empty pages of one document, numbered as in the source."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUFFIXES:
        raise ValueError(f"Unsupported file type: {path.name} (use {', '.join(sorted(SUFFIXES))})")
    if not path.is_file():
        raise ValueError(f"File not found: {path.name}")
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"{path.name}: file is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB")
    if suffix == ".json":
        try:
            pages = [Page(**row) for row in json.loads(path.read_text(encoding="utf-8"))]
            if not all(isinstance(value, str) for p in pages for value in (p.page_id, p.title, p.text)):
                raise TypeError("page fields must be strings")
        except (json.JSONDecodeError, TypeError, UnicodeDecodeError, RecursionError) as exc:
            raise ValueError(f"{path.name}: expected a list of page_id/title/text objects") from exc
    else:
        if suffix == ".pdf":
            texts = _read_pdf(path)
        else:
            try:
                texts = path.read_text(encoding="utf-8-sig").split("\f")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{path.name}: file is not valid UTF-8") from exc
        stem = slug(path.stem)
        pages = [Page(f"{stem}:p{number}", f"{path.stem} page {number}", text.strip())
                 for number, text in enumerate(texts, 1) if text.strip()]
    if not pages:
        raise ValueError(f"{path.name}: no extractable text (scanned PDFs need OCR, which is not included)")
    return pages


def load_documents(path: Path) -> list[Page]:
    """Load one file, or every supported file in a directory (sorted, recursive)."""
    path = Path(path)
    if path.is_dir():
        files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES)
        if not files:
            raise ValueError("Directory contains no supported documents")
        pages = [page for file in files for page in load_document(file)]
    else:
        pages = load_document(path)
    seen: set[str] = set()
    for page in pages:
        if page.page_id in seen:
            raise ValueError(f"Duplicate page ID across documents: {page.page_id}")
        seen.add(page.page_id)
    return pages


def _sentences(text: str, max_words: int) -> list[list[str]]:
    result = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n{2,}", text.strip()):
        words = sentence.split()
        # A sentence longer than a whole chunk is cut into word windows.
        result.extend(words[i:i + max_words] for i in range(0, len(words), max_words))
    return result


def chunk_pages(pages: list[Page], max_words: int = DEFAULT_MAX_WORDS,
                overlap_words: int = DEFAULT_OVERLAP_WORDS) -> list[Chunk]:
    """Group whole sentences into chunks of at most max_words, within one page."""
    if max_words < 1 or not 0 <= overlap_words < max_words:
        raise ValueError("Require max_words >= 1 and 0 <= overlap_words < max_words")
    chunks = []
    for page in pages:
        groups: list[list[list[str]]] = []
        current: list[list[str]] = []
        for sentence in _sentences(page.text, max_words):
            if current and sum(map(len, current)) + len(sentence) > max_words:
                groups.append(current)
                # Carry trailing whole sentences forward as overlap.
                carry: list[list[str]] = []
                for previous in reversed(current):
                    if sum(map(len, carry)) + len(previous) > overlap_words:
                        break
                    carry.insert(0, previous)
                while carry and sum(map(len, carry)) + len(sentence) > max_words:
                    carry.pop(0)
                current = carry
            current.append(sentence)
        if current:
            groups.append(current)
        for number, group in enumerate(groups, 1):
            text = " ".join(word for sentence in group for word in sentence)
            chunk_id = page.page_id if len(groups) == 1 else f"{page.page_id}#c{number}"
            chunks.append(Chunk(chunk_id, page.page_id, page.title, text))
    return chunks
