"""Phase 2 tests: loaders, chunkers, embedding math. Offline and fast.

The semantic chunker is tested with a FAKE embedder (topic -> fixed vector), so
we control exactly where the "meaning" changes.
"""

import numpy as np
import pytest

from app.embeddings.base import cosine_similarity, normalize
from app.ingestion.chunkers import (
    FixedSizeChunker,
    RecursiveChunker,
    SemanticChunker,
    chunk_document,
)
from app.ingestion.loaders import UnsupportedFileType, clean_pdf_text, load_file
from app.ingestion.pipeline import ingest_file
from app.llm.cost import estimate_tokens

LONG_TEXT = "\n\n".join(
    f"Paragraph {i}. " + " ".join(f"Sentence {i}-{j} talks about topic {i}." for j in range(8))
    for i in range(6)
)


# ---------------------------------------------------------------- loaders
def test_clean_pdf_text_joins_broken_lines():
    raw = "2. Equipment\nEvery employee gets a\nlaptop within 5 days.\nInternet is paid."
    assert clean_pdf_text(raw) == (
        "2. Equipment\n\nEvery employee gets a laptop within 5 days.\n\nInternet is paid."
    )


def test_clean_pdf_text_rejoins_hyphenated_words():
    assert clean_pdf_text("reim-\nbursed monthly.") == "reimbursed monthly."


def test_load_markdown(tmp_path):
    f = tmp_path / "faq.md"
    f.write_text("# FAQ\n\nHello   world.\r\n", encoding="utf-8")
    doc = load_file(f)
    assert doc.file_type == "md"
    assert doc.pages[0].page_number is None
    assert doc.full_text == "# FAQ\n\nHello world."


def test_same_content_same_id_changed_content_new_id(tmp_path):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("policy v1", encoding="utf-8")
    b.write_text("policy v1", encoding="utf-8")
    assert load_file(a).doc_id == load_file(b).doc_id  # duplicate upload -> same id
    b.write_text("policy v2", encoding="utf-8")
    assert load_file(a).doc_id != load_file(b).doc_id  # edited file -> new version


def test_unsupported_type(tmp_path):
    f = tmp_path / "image.png"
    f.write_bytes(b"\x89PNG")
    with pytest.raises(UnsupportedFileType):
        load_file(f)


def test_load_sample_pdf_keeps_page_numbers():
    doc = load_file("data/samples/northwind_handbook.pdf")
    assert [p.page_number for p in doc.pages] == [1, 2, 3, 4]
    assert "10 calendar days" in doc.pages[1].text


# ---------------------------------------------------------------- chunkers
def test_fixed_chunker_respects_size_and_overlaps():
    chunks = FixedSizeChunker(chunk_size=50, overlap=10).split_text(LONG_TEXT)
    assert len(chunks) > 3
    assert all(estimate_tokens(c) <= 52 for c in chunks)  # decode/encode can shift by a token
    # overlap: the end of chunk 0 reappears at the start of chunk 1
    assert chunks[0][-15:].strip().split()[-1] in chunks[1]


def test_fixed_chunker_rejects_bad_overlap():
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=10, overlap=10)


def test_recursive_chunker_respects_size_and_keeps_whole_sentences():
    chunks = RecursiveChunker(chunk_size=60, overlap=0).split_text(LONG_TEXT)
    assert all(estimate_tokens(c) <= 60 for c in chunks)
    assert all(c.rstrip().endswith(".") for c in chunks)  # never cut mid-sentence here


def test_recursive_chunker_small_text_is_one_chunk():
    assert RecursiveChunker(chunk_size=100).split_text("Short text.") == ["Short text."]


def test_recursive_overlap_repeats_previous_sentence():
    chunks = RecursiveChunker(chunk_size=60, overlap=15).split_text(LONG_TEXT)
    last_sentence_of_first = chunks[0].split(". ")[-1]
    assert last_sentence_of_first.rstrip(".") in chunks[1]


def _topic_embedder(sentences: list[str]) -> np.ndarray:
    """Fake embedding: sentences about cats point one way, about tax another."""
    return np.array([[1.0, 0.1] if "cat" in s.lower() else [0.1, 1.0] for s in sentences])


def test_semantic_chunker_splits_where_topic_changes():
    text = (
        "Cats sleep a lot every day. A cat likes warm places. Many cat owners buy cat beds. "
        "Tax returns are due in April. The tax office checks every form. Late tax filing costs money."
    )
    chunks = SemanticChunker(
        _topic_embedder, breakpoint_percentile=20, min_chunk_size=1
    ).split_text(text)
    assert len(chunks) == 2
    assert "cat" in chunks[0].lower() and "tax" not in chunks[0].lower()
    assert "tax" in chunks[1].lower() and "cat" not in chunks[1].lower()


def test_semantic_chunker_does_not_split_numbered_heading():
    text = "2. Equipment and Internet. Every cat gets a laptop. Cats love laptops. Tax is due in April."
    chunks = SemanticChunker(_topic_embedder, min_chunk_size=5).split_text(text)
    assert all(c.strip() != "2." for c in chunks)
    assert all(estimate_tokens(c) >= 5 for c in chunks)


def test_chunk_document_attaches_metadata():
    doc = load_file("data/samples/northwind_handbook.pdf")
    chunks = chunk_document(doc, RecursiveChunker(chunk_size=64, overlap=8))
    assert {c.page for c in chunks} == {1, 2, 3, 4}
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].chunk_id == f"{doc.doc_id}-0"
    assert chunks[0].metadata["chunker"] == "recursive"


# ---------------------------------------------------------------- embeddings
def test_normalize_makes_unit_length():
    v = normalize(np.array([[3.0, 4.0], [1.0, 0.0]]))
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)
    assert np.allclose(v[0], [0.6, 0.8])


def test_cosine_similarity_ranks_by_direction_not_length():
    docs = normalize(np.array([[1.0, 0.0], [0.0, 1.0], [10.0, 1.0]]))
    q = normalize(np.array([1.0, 0.0]))
    sims = cosine_similarity(q, docs)
    assert sims[0] == pytest.approx(1.0)
    assert sims[1] == pytest.approx(0.0)
    assert sims[2] > 0.99  # long vector, same direction -> still very similar


class FakeEmbedder:
    name, dim = "fake", 3

    def embed_documents(self, texts):
        return normalize(np.ones((len(texts), 3)))

    def embed_query(self, text):
        return normalize(np.ones(3))


def test_ingest_file_returns_one_vector_per_chunk():
    result = ingest_file("data/samples/engineering_faq.md", RecursiveChunker(64, 8), FakeEmbedder())
    assert len(result.chunks) == result.vectors.shape[0] > 1
    assert result.vectors.shape[1] == 3
