"""
Part 2 deliverable: In-memory RAG.

Pipeline:
    1. Load corpus (Markdown / plain text)
    2. Chunk into ~CHUNK_SIZE-character overlapping windows
    3. Embed with sentence-transformers (MiniLM, 384-dim)
    4. Index with FAISS (IndexFlatIP + L2-normalized vectors == cosine similarity)
    5. Retrieve top-K chunks for any query

The module exposes a single class, ``RAGStore``, with two methods that we
will need from Part 3 onward:
    * ``RAGStore.retrieve(query, k=...)``  -> list of (chunk, score)
    * ``RAGStore.format_context(chunks)``  -> a string ready to be injected
                                              into the LLM prompt.

A small CLI is included so the file is runnable on its own:
    python -m app.rag "What is a Pod?"
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import faiss  # type: ignore[import-untyped]
import numpy as np
from sentence_transformers import SentenceTransformer

from app import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------
@dataclass
class Chunk:
    """A single retrievable piece of text plus where it came from."""

    text: str
    source: str
    chunk_id: int


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float  # cosine similarity in [-1, 1]


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def _split_into_chunks(
    text: str,
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[str]:
    """Split a long string into overlapping chunks.

    The splitter is paragraph-aware: it greedily packs whole paragraphs into a
    chunk until adding another paragraph would exceed ``chunk_size``. Only when
    a single paragraph is larger than ``chunk_size`` does it fall back to a
    raw character-window split with overlap. Paragraph-aware chunks retrieve
    far better than naive fixed windows because semantic units stay together.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    buf = ""

    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            if buf:
                chunks.append(buf)
                buf = ""
            for start in range(0, len(paragraph), chunk_size - overlap):
                chunks.append(paragraph[start : start + chunk_size])
            continue

        candidate = (buf + "\n\n" + paragraph) if buf else paragraph
        if len(candidate) <= chunk_size:
            buf = candidate
        else:
            chunks.append(buf)
            buf = paragraph

    if buf:
        chunks.append(buf)
    return chunks


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------
class RAGStore:
    """In-memory FAISS-backed vector store with a one-shot ``build`` API."""

    def __init__(self, embedding_model_name: str = config.EMBEDDING_MODEL) -> None:
        logger.info("loading embedding model: %s", embedding_model_name)
        self.embedder = SentenceTransformer(embedding_model_name)
        self.dim = self.embedder.get_sentence_embedding_dimension()
        # IndexFlatIP = exact inner-product search. Combined with L2-normalized
        # vectors this is mathematically identical to cosine similarity.
        self.index = faiss.IndexFlatIP(self.dim)
        self.chunks: list[Chunk] = []

    # -- ingestion ---------------------------------------------------------
    def add_documents(self, docs: Iterable[tuple[str, str]]) -> None:
        """Add (source_name, text) pairs to the store."""
        new_chunks: list[Chunk] = []
        for source, text in docs:
            for piece in _split_into_chunks(text):
                new_chunks.append(
                    Chunk(text=piece, source=source, chunk_id=len(self.chunks) + len(new_chunks))
                )

        if not new_chunks:
            return

        embeddings = self.embedder.encode(
            [c.text for c in new_chunks],
            normalize_embeddings=True,  # required for cosine == inner product
            show_progress_bar=False,
        )
        self.index.add(np.asarray(embeddings, dtype=np.float32))
        self.chunks.extend(new_chunks)
        logger.info(
            "indexed %d new chunks (total: %d)", len(new_chunks), len(self.chunks)
        )

    @classmethod
    def from_file(cls, path: Path | str) -> "RAGStore":
        path = Path(path)
        store = cls()
        store.add_documents([(path.name, path.read_text(encoding="utf-8"))])
        return store

    # -- retrieval ---------------------------------------------------------
    def retrieve(self, query: str, k: int = config.TOP_K) -> list[RetrievedChunk]:
        if not self.chunks:
            raise RuntimeError("RAGStore is empty - call add_documents() first.")
        query_vec = self.embedder.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )
        scores, ids = self.index.search(np.asarray(query_vec, dtype=np.float32), k)
        results: list[RetrievedChunk] = []
        for score, idx in zip(scores[0], ids[0]):
            if idx == -1:
                continue
            results.append(RetrievedChunk(chunk=self.chunks[int(idx)], score=float(score)))
        return results

    @staticmethod
    def format_context(retrieved: list[RetrievedChunk]) -> str:
        """Format retrieved chunks for injection into an LLM prompt."""
        parts = []
        for i, r in enumerate(retrieved, start=1):
            parts.append(
                f"[Source {i} | {r.chunk.source}#chunk{r.chunk.chunk_id} "
                f"| score={r.score:.3f}]\n{r.chunk.text}"
            )
        return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# CLI (also doubles as a quick test harness)
# ---------------------------------------------------------------------------
def _cli() -> int:
    from app.logging_config import setup_logging
    setup_logging()

    parser = argparse.ArgumentParser(description="Query the in-memory RAG store.")
    parser.add_argument("query", nargs="?", default="What is a Pod in Kubernetes?")
    parser.add_argument("--corpus", default=str(config.DEFAULT_CORPUS))
    parser.add_argument("--k", type=int, default=config.TOP_K)
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args()

    t0 = time.perf_counter()
    store = RAGStore.from_file(args.corpus)
    build_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    hits = store.retrieve(args.query, k=args.k)
    retrieve_ms = (time.perf_counter() - t1) * 1000

    if args.json:
        print(
            json.dumps(
                {
                    "query": args.query,
                    "build_seconds": round(build_s, 3),
                    "retrieve_ms": round(retrieve_ms, 2),
                    "results": [
                        {
                            "score": r.score,
                            "source": r.chunk.source,
                            "chunk_id": r.chunk.chunk_id,
                            "text": r.chunk.text,
                        }
                        for r in hits
                    ],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    print("=" * 78)
    print(f"QUERY: {args.query}")
    print(f"(built index in {build_s:.2f}s, retrieved in {retrieve_ms:.1f}ms)")
    print("=" * 78)
    for i, r in enumerate(hits, 1):
        print(f"\n--- Hit {i}  score={r.score:.3f}  source={r.chunk.source}#{r.chunk.chunk_id} ---")
        print(r.chunk.text)
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
