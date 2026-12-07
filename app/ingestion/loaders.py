"""Loaders: turn a file into clean text + metadata.

Step 1 of ingestion. Every file type becomes the same shape - a LoadedDocument
made of Pages - so the chunker doesn't care whether it came from a PDF or a .md.

Metadata we keep (needed later):
  - source_file + page  -> for citations ("handbook.pdf, page 2")
  - content_hash        -> same content = same id, so re-uploading a file
                           doesn't create duplicates, and a CHANGED file
                           is detected as a new version (stale-data handling)
  - loaded_at           -> lets us prefer newer documents
"""

import hashlib
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_TYPES = {".pdf", ".md", ".markdown", ".txt"}


@dataclass
class Page:
    text: str
    page_number: int | None = None  # None for files without pages (md, txt)


@dataclass
class LoadedDocument:
    source_file: str
    file_type: str
    pages: list[Page]
    content_hash: str
    loaded_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def doc_id(self) -> str:
        return self.content_hash[:16]

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)


class UnsupportedFileType(ValueError):
    pass


def clean_pdf_text(text: str) -> str:
    """Repair the line breaks PDFs insert in the middle of sentences.

    PDFs store text as positioned lines, not paragraphs. A line that doesn't end
    with sentence punctuation is almost always a continuation of the next line.
    """
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join hyphenated words: "busi-\nness"
    out: list[str] = []
    for line in (ln.strip() for ln in text.splitlines()):
        if not line:
            continue
        if out and not re.search(r"[.!?:]$", out[-1]) and not _looks_like_heading(out[-1]):
            out[-1] = f"{out[-1]} {line}"  # continuation -> join with a space
        else:
            out.append(line)
    return "\n\n".join(out)


def _looks_like_heading(line: str) -> bool:
    # Short line starting with a number or written in Title Case, e.g. "2. Equipment and Internet"
    return len(line) < 60 and bool(
        re.match(r"^(\d+(\.\d+)*\.?\s|[A-Z][a-z]+(\s[A-Z][a-z]+)*$)", line)
    )


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace(" ", " ")  # non-breaking space -> space
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_file(path: str | Path) -> LoadedDocument:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_TYPES:
        raise UnsupportedFileType(f"{path.name}: supported types are {sorted(SUPPORTED_TYPES)}")

    raw = path.read_bytes()
    content_hash = hashlib.sha256(raw).hexdigest()

    if suffix == ".pdf":
        reader = PdfReader(path)
        pages = [
            Page(_normalize(clean_pdf_text(p.extract_text() or "")), page_number=i)
            for i, p in enumerate(reader.pages, start=1)
        ]
        pages = [p for p in pages if p.text]  # skip blank pages (scanned images have no text!)
    else:
        pages = [Page(_normalize(raw.decode("utf-8", errors="replace")))]

    return LoadedDocument(path.name, suffix.lstrip("."), pages, content_hash)
