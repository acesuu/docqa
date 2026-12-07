"""Chunkers: cut a document into small pieces ("chunks") for retrieval.

Why chunk at all?
  - Embeddings work best on focused text: one vector for a whole 50-page PDF
    would blur every topic together.
  - We only want to send the RELEVANT pieces to the LLM (cheaper, faster, and
    less distracting than the whole document).

The two knobs:
  - chunk_size: too small -> a chunk lacks context ("It expires on 31 March" -
    WHAT expires?). Too big -> mixes topics, retrieval gets less precise, and
    each answer costs more tokens.
  - overlap: repeat the end of one chunk at the start of the next, so a fact
    that sits on a boundary isn't cut in half.

Three strategies, from simplest to smartest:
  1. FixedSizeChunker  - every N tokens. Fast, but cuts mid-sentence.
  2. RecursiveChunker  - split on paragraphs, then lines, then sentences, then
                         words - only as fine as needed. The usual default.
  3. SemanticChunker   - split where the TOPIC changes, measured with
                         embeddings. Smartest, but needs an embedding model.

Sizes are measured in tokens (what models and prices count), not characters.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from app.ingestion.loaders import LoadedDocument
from app.llm.cost import TOKENIZER, estimate_tokens


@dataclass
class Chunk:
    text: str
    doc_id: str
    source_file: str
    page: int | None
    chunk_index: int  # position within the document
    token_count: int
    metadata: dict = field(default_factory=dict)

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_id}-{self.chunk_index}"


class Chunker(Protocol):
    name: str

    def split_text(self, text: str) -> list[str]: ...


def chunk_document(doc: LoadedDocument, chunker: Chunker) -> list[Chunk]:
    """Chunk page by page, so every chunk knows its page number (for citations).

    Trade-off: a chunk never spans two pages. Usually fine; a paragraph broken
    across a page break is split in two.
    """
    chunks: list[Chunk] = []
    for page in doc.pages:
        for text in chunker.split_text(page.text):
            chunks.append(
                Chunk(
                    text=text,
                    doc_id=doc.doc_id,
                    source_file=doc.source_file,
                    page=page.page_number,
                    chunk_index=len(chunks),
                    token_count=estimate_tokens(text),
                    metadata={"chunker": chunker.name, "loaded_at": doc.loaded_at.isoformat()},
                )
            )
    return chunks


# ---------------------------------------------------------------- 1. fixed size
class FixedSizeChunker:
    """Slide a window of `chunk_size` tokens, stepping by (chunk_size - overlap)."""

    name = "fixed"

    def __init__(self, chunk_size: int = 256, overlap: int = 32):
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        self.chunk_size, self.overlap = chunk_size, overlap

    def split_text(self, text: str) -> list[str]:
        tokens = TOKENIZER.encode(text)
        step = self.chunk_size - self.overlap
        chunks = []
        for start in range(0, len(tokens), step):
            chunks.append(TOKENIZER.decode(tokens[start : start + self.chunk_size]).strip())
            if start + self.chunk_size >= len(tokens):
                break
        return [c for c in chunks if c]


# ----------------------------------------------------------------- 2. recursive
class RecursiveChunker:
    """Split on the biggest natural boundary that keeps pieces under chunk_size.

    1. Try paragraphs ("\\n\\n"). Small enough? Done.
    2. A paragraph still too big? Split IT on lines, then sentences, then words.
    3. Merge neighbouring small pieces back together up to chunk_size, so we
       don't end up with hundreds of one-sentence chunks.
    """

    name = "recursive"
    SEPARATORS = ["\n\n", "\n", ". ", " "]

    def __init__(
        self,
        chunk_size: int = 256,
        overlap: int = 32,
        length_fn: Callable[[str], int] = estimate_tokens,
    ):
        self.chunk_size, self.overlap, self.length = chunk_size, overlap, length_fn

    def split_text(self, text: str) -> list[str]:
        return self._merge(self._split(text, self.SEPARATORS))

    def _split(self, text: str, separators: list[str]) -> list[str]:
        if self.length(text) <= self.chunk_size or not separators:
            return [text]
        sep, rest = separators[0], separators[1:]
        pieces = [p for p in text.split(sep) if p.strip()]
        if sep == ". ":  # keep the full stop on each sentence
            pieces = [p if p.endswith(".") else p + "." for p in pieces[:-1]] + pieces[-1:]
        out: list[str] = []
        for piece in pieces:
            out.extend(self._split(piece, rest))  # recurse only into pieces that are too big
        return out

    def _merge(self, pieces: list[str]) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []
        for piece in pieces:
            candidate = " ".join([*current, piece])
            if current and self.length(candidate) > self.chunk_size:
                chunks.append(" ".join(current))
                current = self._overlap_tail(current)  # carry the last bit into the next chunk
            current.append(piece)
        if current:
            chunks.append(" ".join(current))
        return [c.strip() for c in chunks if c.strip()]

    def _overlap_tail(self, pieces: list[str]) -> list[str]:
        tail: list[str] = []
        for piece in reversed(pieces):
            if self.length(" ".join([piece, *tail])) > self.overlap:
                break
            tail.insert(0, piece)
        return tail


# ------------------------------------------------------------------ 3. semantic
# End of sentence = . ! or ? after at least two word characters, then whitespace.
# The "two characters" rule stops us splitting headings like "2. Equipment".
_SENTENCE_RE = re.compile(r"(?<=\w\w[.!?])\s+")


class SemanticChunker:
    """Start a new chunk where the meaning shifts.

    1. Split into sentences and embed each one.
    2. Compare each sentence with the next (cosine similarity).
    3. Where similarity drops sharply (bottom `breakpoint_percentile` %), cut.
    4. Never exceed max_chunk_size (fall back to the recursive splitter).
    """

    name = "semantic"

    def __init__(
        self,
        embed_fn: Callable[[list[str]], np.ndarray],
        breakpoint_percentile: float = 25,
        max_chunk_size: int = 384,
        min_chunk_size: int = 20,
    ):
        self.embed = embed_fn
        self.min_chunk_size = min_chunk_size
        self.percentile = breakpoint_percentile
        self.max_chunk_size = max_chunk_size
        self._fallback = RecursiveChunker(max_chunk_size, overlap=0)

    def split_text(self, text: str) -> list[str]:
        sentences = [s.strip() for s in _SENTENCE_RE.split(text.replace("\n", " ")) if s.strip()]
        if len(sentences) <= 2:
            return [" ".join(sentences)] if sentences else []

        vecs = self.embed(sentences)
        vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
        similarity = np.sum(vecs[:-1] * vecs[1:], axis=1)  # sentence i vs i+1
        threshold = np.percentile(similarity, self.percentile)

        groups, current = [], [sentences[0]]
        for sentence, sim in zip(sentences[1:], similarity, strict=True):
            if sim < threshold:
                groups.append(" ".join(current))
                current = []
            current.append(sentence)
        groups.append(" ".join(current))
        groups = self._merge_tiny(groups)

        chunks = []
        for g in groups:
            chunks.extend(
                self._fallback.split_text(g) if estimate_tokens(g) > self.max_chunk_size else [g]
            )
        return chunks

    def _merge_tiny(self, groups: list[str]) -> list[str]:
        """A 3-token chunk carries no useful meaning - glue it to its neighbour."""
        merged: list[str] = []
        for g in groups:
            if merged and estimate_tokens(merged[-1]) < self.min_chunk_size:
                merged[-1] = f"{merged[-1]} {g}"
            else:
                merged.append(g)
        if len(merged) > 1 and estimate_tokens(merged[-1]) < self.min_chunk_size:
            merged[-2] = f"{merged[-2]} {merged.pop()}"
        return merged
