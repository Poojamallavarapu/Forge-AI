"""
forgeai/rag.py
──────────────
Hybrid retrieval: BM25 + dense (FAISS + nomic-embed-text) fused with
Reciprocal Rank Fusion (RRF).

RRF formula: score(d) = Σ  1 / (rrf_k + rank(d))
  summed over both ranked lists (BM25 and dense).
  rrf_k = 60 by default (configurable).

Document loaders support: .txt, .md, .pdf, .csv

Design notes
────────────
- Only ONE model loaded at a time (CPU constraint). Embedding is done
  in a separate call before the agent model is loaded.
- FAISS index is in-memory; no persistence across runs (fast rebuild).
- BM25 is always exact-match capable; dense adds semantic matching.
- Each Chunk carries its source filename and chunk index for citation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


# ─────────────────────────── Data types ──────────────────────────────────────


@dataclass
class Chunk:
    """A single text chunk from a document."""

    text: str
    source_doc: str          # filename (not full path)
    chunk_index: int         # 0-based index within the document
    char_start: int = 0      # character offset in original doc
    char_end: int = 0

    def __post_init__(self) -> None:
        self.char_end = self.char_start + len(self.text)


@dataclass
class RetrievalResult:
    """A retrieved chunk with its fused score."""

    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None


# ─────────────────────────── Document loaders ────────────────────────────────


def _load_txt(path: Path) -> str:
    """Load a plain-text or markdown file."""
    return path.read_text(encoding="utf-8", errors="replace")


def _load_pdf(path: Path) -> str:
    """Load a PDF file; returns concatenated page text."""
    try:
        import pypdf  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError("pypdf required for PDF loading: pip install pypdf") from exc

    text_parts: list[str] = []
    with open(path, "rb") as fh:
        reader = pypdf.PdfReader(fh)
        for page in reader.pages:
            text_parts.append(page.extract_text() or "")
    return "\n".join(text_parts)


def _load_csv_as_text(path: Path) -> str:
    """Load a CSV as a readable text table (for embedding / BM25)."""
    import csv

    lines: list[str] = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames:
            lines.append("Columns: " + ", ".join(reader.fieldnames))
        for row in reader:
            parts = [f"{k}: {v}" for k, v in row.items() if v.strip()]
            lines.append(" | ".join(parts))
    return "\n".join(lines)


def load_document(path: Path) -> str:
    """
    Load a document and return its text content.

    Supported: .txt, .md, .pdf, .csv

    Raises
    ------
    ValueError for unsupported file types.
    FileNotFoundError if the file does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    suffix = path.suffix.lower()
    if suffix in (".txt", ".md"):
        return _load_txt(path)
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".csv":
        return _load_csv_as_text(path)
    raise ValueError(f"Unsupported file type: {suffix}. Supported: .txt, .md, .pdf, .csv")


def inspect_folder(folder: Path, sample_chars: int = 500) -> str:
    """
    Return a human-readable inspection of a document folder for use in
    the intake prompt.

    Lists each file with size, type, and a short content sample.
    """
    lines: list[str] = [f"Document folder: {folder.name}/"]
    supported = {".txt", ".md", ".pdf", ".csv"}

    for f in sorted(folder.iterdir()):
        if not f.is_file():
            continue
        if f.suffix.lower() not in supported:
            continue
        size_kb = f.stat().st_size / 1024
        try:
            sample = load_document(f)[:sample_chars].replace("\n", " ").strip()
        except Exception:
            sample = "(could not read)"
        lines.append(f"\n  [{f.name}] ({size_kb:.1f} KB)\n  Sample: {sample}…")

    return "\n".join(lines)


# ─────────────────────────── Chunker ─────────────────────────────────────────


def chunk_text(
    text: str,
    source_doc: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Chunk]:
    """
    Split text into overlapping chunks by character count, trying to break
    on sentence or word boundaries.

    Parameters
    ----------
    text        : full document text
    source_doc  : filename for citation
    chunk_size  : maximum characters per chunk
    chunk_overlap: characters of overlap between consecutive chunks

    Returns
    -------
    List of Chunk objects.
    """
    if chunk_overlap >= chunk_size:
        chunk_overlap = chunk_size // 4

    chunks: list[Chunk] = []
    start = 0
    idx = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        # Try to break on sentence boundary (. ! ?)
        if end < text_len:
            # Look back up to 100 chars for a good break
            look_back = text[max(start, end - 100) : end]
            for sep in (".\n", "!\n", "?\n", ". ", "! ", "? ", "\n\n", "\n"):
                pos = look_back.rfind(sep)
                if pos >= 0:
                    end = max(start, end - 100) + pos + len(sep)
                    break

        chunk_text_str = text[start:end].strip()
        if chunk_text_str:
            chunks.append(
                Chunk(
                    text=chunk_text_str,
                    source_doc=source_doc,
                    chunk_index=idx,
                    char_start=start,
                    char_end=end,
                )
            )
            idx += 1

        # Advance with overlap
        start = max(start + 1, end - chunk_overlap)

    return chunks


def load_and_chunk_folder(
    folder: Path,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> list[Chunk]:
    """
    Load all supported documents in a folder and return all chunks.

    Parameters
    ----------
    folder       : directory to scan
    chunk_size   : chars per chunk
    chunk_overlap: overlap between chunks

    Returns
    -------
    Flat list of all chunks from all documents.
    """
    all_chunks: list[Chunk] = []
    supported = {".txt", ".md", ".pdf", ".csv"}

    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in supported:
            continue
        try:
            text = load_document(path)
            doc_chunks = chunk_text(text, path.name, chunk_size, chunk_overlap)
            all_chunks.extend(doc_chunks)
            logger.debug("Loaded %s → %d chunks", path.name, len(doc_chunks))
        except Exception as exc:
            logger.warning("Could not load %s: %s", path.name, exc)

    return all_chunks


# ─────────────────────────── BM25 index ──────────────────────────────────────


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + punctuation tokeniser for BM25."""
    import re

    return re.findall(r"\b\w+\b", text.lower())


class BM25Index:
    """
    Wrapper around rank_bm25.BM25Okapi.

    Parameters
    ----------
    chunks : list of Chunk objects to index
    """

    def __init__(self, chunks: list[Chunk]) -> None:
        try:
            from rank_bm25 import BM25Okapi  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError("rank_bm25 required: pip install rank-bm25") from exc

        self.chunks = chunks
        tokenised = [_tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(tokenised)

    def query(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """
        Query the BM25 index.

        Returns list of (chunk_index, score) sorted descending by score.
        """
        tokens = _tokenize(query)
        scores: list[float] = self.bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(i, s) for i, s in ranked[:top_k] if s > 0]


# ─────────────────────────── Dense index (FAISS) ─────────────────────────────


class DenseIndex:
    """
    FAISS flat-L2 index backed by nomic-embed-text embeddings.

    Parameters
    ----------
    chunks         : list of Chunk objects to index
    embedding_model: model name for Ollama embed endpoint
    """

    def __init__(self, chunks: list[Chunk], embedding_model: str = "nomic-embed-text") -> None:
        try:
            import faiss  # type: ignore[import-untyped]
            import numpy as np
        except ImportError as exc:
            raise ImportError("faiss-cpu and numpy required: pip install faiss-cpu numpy") from exc

        from forgeai.llm import embed_texts

        self.chunks = chunks
        self.embedding_model = embedding_model

        texts = [c.text for c in chunks]
        logger.info("Embedding %d chunks with %s…", len(texts), embedding_model)
        embeddings = embed_texts(texts, model=embedding_model)

        arr = np.array(embeddings, dtype="float32")
        dim = arr.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(arr)  # type: ignore[arg-type]
        self.dim = dim

        logger.info("FAISS index built: %d vectors, dim=%d", len(chunks), dim)

    def query(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """
        Query the dense index.

        Returns list of (chunk_index, similarity_score) sorted descending.
        Score is converted from L2 distance: score = 1 / (1 + distance).
        """
        import numpy as np

        from forgeai.llm import embed_texts

        q_emb = embed_texts([query], model=self.embedding_model)[0]
        q_arr = np.array([q_emb], dtype="float32")

        actual_k = min(top_k, len(self.chunks))
        distances, indices = self.index.search(q_arr, actual_k)  # type: ignore[arg-type]

        results: list[tuple[int, float]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            score = 1.0 / (1.0 + float(dist))
            results.append((int(idx), score))
        return results


# ─────────────────────────── RRF fusion ──────────────────────────────────────


def reciprocal_rank_fusion(
    bm25_results: list[tuple[int, float]],
    dense_results: list[tuple[int, float]],
    rrf_k: int = 60,
) -> list[tuple[int, float]]:
    """
    Fuse BM25 and dense ranked lists using Reciprocal Rank Fusion.

    score(d) = Σ  1 / (rrf_k + rank(d))
    Summed over each ranked list that contains document d.
    Rank is 1-based.

    Parameters
    ----------
    bm25_results  : [(chunk_idx, bm25_score), ...] sorted descending
    dense_results : [(chunk_idx, dense_score), ...] sorted descending
    rrf_k         : constant (default 60)

    Returns
    -------
    List of (chunk_idx, rrf_score) sorted descending by RRF score.
    """
    scores: dict[int, float] = {}

    for rank, (idx, _) in enumerate(bm25_results, start=1):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

    for rank, (idx, _) in enumerate(dense_results, start=1):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


# ─────────────────────────── Hybrid retriever ────────────────────────────────


class HybridRetriever:
    """
    Hybrid retriever combining BM25 + FAISS dense search via RRF.

    Usage
    -----
    retriever = HybridRetriever.from_folder(folder_path, config)
    results = retriever.retrieve("What is the leave policy?", top_k=6)
    """

    def __init__(
        self,
        chunks: list[Chunk],
        bm25_index: BM25Index,
        dense_index: DenseIndex | None,
        rrf_k: int = 60,
    ) -> None:
        self.chunks = chunks
        self.bm25_index = bm25_index
        self.dense_index = dense_index
        self.rrf_k = rrf_k

    @classmethod
    def from_folder(
        cls,
        folder: Path,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        rrf_k: int = 60,
        embedding_model: str = "nomic-embed-text",
        skip_dense: bool = False,
    ) -> HybridRetriever:
        """
        Build a HybridRetriever from a document folder.

        Parameters
        ----------
        folder          : directory to scan for documents
        chunk_size      : chars per chunk
        chunk_overlap   : overlap between chunks
        rrf_k           : RRF constant
        embedding_model : Ollama embedding model
        skip_dense      : if True, skip dense index (BM25 only, faster for tests)
        """
        chunks = load_and_chunk_folder(folder, chunk_size, chunk_overlap)
        if not chunks:
            raise ValueError(f"No supported documents found in {folder}")

        bm25_index = BM25Index(chunks)

        dense_index: DenseIndex | None = None
        if not skip_dense:
            try:
                dense_index = DenseIndex(chunks, embedding_model=embedding_model)
            except Exception as exc:
                logger.warning(
                    "Dense index build failed (%s); falling back to BM25-only.", exc
                )

        return cls(chunks, bm25_index, dense_index, rrf_k=rrf_k)

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        mode: str = "hybrid",
    ) -> list[RetrievalResult]:
        """
        Retrieve the top-k most relevant chunks for a query.

        Parameters
        ----------
        query  : user question
        top_k  : number of chunks to return
        mode   : "hybrid" | "bm25" | "dense"

        Returns
        -------
        List of RetrievalResult sorted by fused score descending.
        """
        fetch_k = max(top_k * 3, 20)  # over-fetch before fusion

        bm25_results: list[tuple[int, float]] = []
        dense_results: list[tuple[int, float]] = []

        if mode in ("hybrid", "bm25"):
            bm25_results = self.bm25_index.query(query, top_k=fetch_k)

        if mode in ("hybrid", "dense") and self.dense_index is not None:
            dense_results = self.dense_index.query(query, top_k=fetch_k)

        if mode == "dense" and self.dense_index is None:
            logger.warning("Dense index not available; falling back to BM25.")
            bm25_results = self.bm25_index.query(query, top_k=fetch_k)

        if mode == "hybrid":
            fused = reciprocal_rank_fusion(bm25_results, dense_results, self.rrf_k)
        elif mode == "bm25":
            fused = bm25_results
        else:  # dense
            fused = dense_results

        # Build result objects
        bm25_rank_map = {idx: r for r, (idx, _) in enumerate(bm25_results, 1)}
        dense_rank_map = {idx: r for r, (idx, _) in enumerate(dense_results, 1)}

        results: list[RetrievalResult] = []
        for chunk_idx, score in fused[:top_k]:
            if chunk_idx >= len(self.chunks):
                continue
            results.append(
                RetrievalResult(
                    chunk=self.chunks[chunk_idx],
                    score=score,
                    bm25_rank=bm25_rank_map.get(chunk_idx),
                    dense_rank=dense_rank_map.get(chunk_idx),
                )
            )
        return results

    def retrieve_for_topic(
        self,
        topic: str,
        top_k: int = 4,
    ) -> list[RetrievalResult]:
        """Convenience wrapper for groundability guard."""
        return self.retrieve(topic, top_k=top_k, mode="hybrid")
