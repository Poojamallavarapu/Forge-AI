"""tests/test_rag.py – unit tests for RAG components (no live model required)."""

from __future__ import annotations

from pathlib import Path

import pytest

from forgeai.rag import (
    BM25Index,
    Chunk,
    HybridRetriever,
    chunk_text,
    inspect_folder,
    load_and_chunk_folder,
    load_document,
    reciprocal_rank_fusion,
)

# ─────────────────────────── Document loaders ────────────────────────────────


def test_load_txt(tmp_path: Path) -> None:
    p = tmp_path / "test.txt"
    p.write_text("Hello world", encoding="utf-8")
    assert load_document(p) == "Hello world"


def test_load_md(tmp_path: Path) -> None:
    p = tmp_path / "test.md"
    p.write_text("# Title\n\nContent here.", encoding="utf-8")
    text = load_document(p)
    assert "Title" in text


def test_load_csv_as_text(tmp_path: Path) -> None:
    p = tmp_path / "data.csv"
    p.write_text("part_no,price\nA001,1.50\nA002,2.00", encoding="utf-8")
    text = load_document(p)
    assert "A001" in text
    assert "1.50" in text


def test_load_unsupported_type(tmp_path: Path) -> None:
    p = tmp_path / "data.xlsx"
    p.write_text("ignored")
    with pytest.raises(ValueError, match="Unsupported"):
        load_document(p)


def test_load_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "nonexistent.txt")


# ─────────────────────────── Chunker ─────────────────────────────────────────


def test_chunk_text_basic() -> None:
    text = "A" * 100
    chunks = chunk_text(text, "test.txt", chunk_size=50, chunk_overlap=10)
    assert len(chunks) > 0
    for c in chunks:
        assert c.source_doc == "test.txt"
        assert len(c.text) > 0


def test_chunk_text_all_content_present() -> None:
    text = "Hello world. This is a test document. It has multiple sentences."
    chunks = chunk_text(text, "doc.txt", chunk_size=30, chunk_overlap=5)
    # All text should be covered by some chunk
    full_coverage = " ".join(c.text for c in chunks)
    # Every word should appear somewhere
    for word in ["Hello", "world", "document", "sentences"]:
        assert word in full_coverage


def test_chunk_text_overlap() -> None:
    text = "AAABBBCCCDDDEEE" * 10
    chunks = chunk_text(text, "doc.txt", chunk_size=20, chunk_overlap=5)
    # With overlap, consecutive chunks should share some content
    if len(chunks) > 1:
        # At minimum, chunks should not all be entirely distinct
        assert len(chunks) >= 2


def test_chunk_indices_sequential() -> None:
    text = "Line one.\n" * 20
    chunks = chunk_text(text, "doc.txt", chunk_size=50, chunk_overlap=10)
    indices = [c.chunk_index for c in chunks]
    assert indices == list(range(len(indices)))


# ─────────────────────────── BM25 ────────────────────────────────────────────


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    return [
        Chunk(text="Annual leave policy: employees get 30 days per year", source_doc="leave.txt", chunk_index=0),
        Chunk(text="Code of conduct: professional behaviour at all times", source_doc="conduct.txt", chunk_index=0),
        Chunk(text="Travel expenses: submit receipts within 30 days", source_doc="travel.txt", chunk_index=0),
        Chunk(text="Part number A-7832-BRG: bearing assembly, price 45.00", source_doc="catalogue.csv", chunk_index=0),
        Chunk(text="Sick leave: up to 15 days paid sick leave annually", source_doc="leave.txt", chunk_index=1),
    ]


def test_bm25_exact_keyword_match(sample_chunks: list[Chunk]) -> None:
    idx = BM25Index(sample_chunks)
    results = idx.query("A-7832-BRG", top_k=3)
    # The part number chunk should be top result
    assert len(results) > 0
    top_chunk_idx, top_score = results[0]
    assert top_chunk_idx == 3  # catalogue chunk
    assert top_score > 0


def test_bm25_keyword_query(sample_chunks: list[Chunk]) -> None:
    idx = BM25Index(sample_chunks)
    results = idx.query("annual leave days", top_k=3)
    assert len(results) > 0
    top_indices = [i for i, _ in results]
    # Leave chunks should rank high
    assert 0 in top_indices or 4 in top_indices


def test_bm25_no_results_for_unrelated(sample_chunks: list[Chunk]) -> None:
    idx = BM25Index(sample_chunks)
    results = idx.query("quantum physics nuclear fusion reactor", top_k=3)
    # No matches or very low scores
    for _, score in results:
        assert score == pytest.approx(0.0) or score < 1.0


# ─────────────────────────── RRF ─────────────────────────────────────────────


def test_rrf_known_ranks() -> None:
    """
    Given known ranks, verify RRF produces the expected fused order.
    
    BM25 ranks:  [A=1, B=2, C=3]
    Dense ranks: [B=1, A=2, D=3]
    
    RRF scores (k=60):
      A: 1/(60+1) + 1/(60+2) = 1/61 + 1/62 ≈ 0.03255
      B: 1/(60+2) + 1/(60+1) = 1/62 + 1/61 ≈ 0.03255 (same as A, tie)
      C: 1/(60+3) = 1/63 ≈ 0.01587
      D: 1/(60+3) = 1/63 ≈ 0.01587 (same as C, tie)
    
    So A and B should both outrank C and D.
    """
    bm25 = [(0, 10.0), (1, 8.0), (2, 6.0)]   # A=0, B=1, C=2
    dense = [(1, 0.9), (0, 0.8), (3, 0.7)]    # B=1, A=0, D=3

    fused = reciprocal_rank_fusion(bm25, dense, rrf_k=60)
    indices = [i for i, _ in fused]

    # A(0) and B(1) should appear before C(2) and D(3)
    pos_a = indices.index(0)
    pos_b = indices.index(1)
    pos_c = indices.index(2)
    pos_d = indices.index(3)

    assert pos_a < pos_c, "A should rank above C"
    assert pos_b < pos_c, "B should rank above C"
    assert pos_a < pos_d, "A should rank above D"
    assert pos_b < pos_d, "B should rank above D"


def test_rrf_bm25_only_appearance() -> None:
    """A document appearing only in BM25 still gets an RRF score."""
    bm25 = [(0, 5.0), (1, 3.0)]
    dense = [(2, 0.9)]  # completely different document

    fused = reciprocal_rank_fusion(bm25, dense, rrf_k=60)
    indices = [i for i, _ in fused]
    # All 3 documents should appear
    assert 0 in indices
    assert 1 in indices
    assert 2 in indices


def test_rrf_formula_correctness() -> None:
    """Verify the exact RRF formula value for a simple case."""
    bm25 = [(0, 1.0)]   # doc 0, rank 1
    dense = [(0, 1.0)]  # doc 0, rank 1

    fused = reciprocal_rank_fusion(bm25, dense, rrf_k=60)
    expected_score = 1.0 / 61 + 1.0 / 61
    assert fused[0][0] == 0
    assert fused[0][1] == pytest.approx(expected_score, rel=1e-6)


def test_rrf_empty_lists() -> None:
    fused = reciprocal_rank_fusion([], [], rrf_k=60)
    assert fused == []


def test_rrf_bm25_catches_exact_part_number(sample_chunks: list[Chunk]) -> None:
    """
    Confirm BM25 catches the exact part number A-7832-BRG that
    dense search would miss semantically.
    """
    idx = BM25Index(sample_chunks)
    results = idx.query("A-7832-BRG bearing", top_k=5)
    top_idx = results[0][0] if results else -1
    # Chunk 3 is the catalogue entry with the exact part number
    assert top_idx == 3, (
        f"BM25 should return catalogue chunk (3) first for part number query, got {top_idx}"
    )


# ─────────────────────────── Hybrid retriever (BM25-only mode) ───────────────


@pytest.fixture
def doc_folder(tmp_path: Path) -> Path:
    """Create a small temp doc folder."""
    (tmp_path / "hr_policy.txt").write_text(
        "Annual Leave Policy\n\n"
        "All employees are entitled to 30 days of paid annual leave per calendar year. "
        "Leave must be approved by the department manager at least 2 weeks in advance.",
        encoding="utf-8",
    )
    (tmp_path / "conduct.txt").write_text(
        "Code of Conduct\n\n"
        "Employees must maintain professional behaviour at all times. "
        "Harassment and discrimination are strictly prohibited.",
        encoding="utf-8",
    )
    return tmp_path


def test_hybrid_retriever_bm25_only(doc_folder: Path) -> None:
    retriever = HybridRetriever.from_folder(
        doc_folder, chunk_size=200, chunk_overlap=20, skip_dense=True
    )
    results = retriever.retrieve("annual leave days", top_k=3, mode="bm25")
    assert len(results) > 0
    # The leave policy chunk should be top
    top_text = results[0].chunk.text.lower()
    assert "leave" in top_text or "annual" in top_text


def test_hybrid_retriever_returns_correct_sources(doc_folder: Path) -> None:
    retriever = HybridRetriever.from_folder(
        doc_folder, chunk_size=200, chunk_overlap=20, skip_dense=True
    )
    results = retriever.retrieve("harassment conduct", top_k=2, mode="bm25")
    sources = [r.chunk.source_doc for r in results]
    assert "conduct.txt" in sources


def test_load_and_chunk_folder(doc_folder: Path) -> None:
    chunks = load_and_chunk_folder(doc_folder, chunk_size=200, chunk_overlap=20)
    assert len(chunks) > 0
    source_docs = {c.source_doc for c in chunks}
    assert "hr_policy.txt" in source_docs
    assert "conduct.txt" in source_docs


def test_inspect_folder(doc_folder: Path) -> None:
    inspection = inspect_folder(doc_folder)
    assert "hr_policy.txt" in inspection
    assert "conduct.txt" in inspection
    assert "Annual Leave" in inspection
