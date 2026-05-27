"""
Bonus 3 deliverable: drop-in Qdrant-backed alternative to the in-memory
``RAGStore`` from ``app/rag.py``.

Same public surface (``add_documents`` / ``retrieve`` / ``format_context``),
so the agent and the FastAPI app don't need to know which backend they're
talking to - selection is driven by the ``VECTOR_BACKEND`` env var.

This module is intentionally lazy-imported - if you never set
``VECTOR_BACKEND=qdrant`` you don't need the ``qdrant-client`` package.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from app import config
from app.rag import Chunk, RetrievedChunk, _split_into_chunks

logger = logging.getLogger(__name__)


class QdrantRAGStore:
    """Same contract as ``app.rag.RAGStore`` but persists vectors in Qdrant."""

    def __init__(
        self,
        url: str = config.QDRANT_URL,
        collection: str = config.QDRANT_COLLECTION,
        embedding_model_name: str = config.EMBEDDING_MODEL,
    ) -> None:
        logger.info("loading embedding model: %s", embedding_model_name)
        self.embedder = SentenceTransformer(embedding_model_name)
        self.dim = self.embedder.get_sentence_embedding_dimension()
        self.collection = collection

        logger.info("connecting to Qdrant at %s", url)
        self.client = QdrantClient(url=url)

        if not self.client.collection_exists(collection):
            self.client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
            )
            logger.info("created collection %r", collection)
        else:
            logger.info("reusing collection %r", collection)

    # -- ingestion ---------------------------------------------------------
    def add_documents(self, docs: Iterable[tuple[str, str]]) -> None:
        chunks: list[Chunk] = []
        for source, text in docs:
            for piece in _split_into_chunks(text):
                chunks.append(
                    Chunk(text=piece, source=source, chunk_id=len(chunks))
                )

        if not chunks:
            return

        vectors = self.embedder.encode(
            [c.text for c in chunks],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        points = [
            PointStruct(
                id=i,
                vector=v.tolist(),
                payload={"text": c.text, "source": c.source, "chunk_id": c.chunk_id},
            )
            for i, (c, v) in enumerate(zip(chunks, np.asarray(vectors, dtype=np.float32)))
        ]
        self.client.upsert(collection_name=self.collection, points=points)
        logger.info("upserted %d points", len(points))

    @classmethod
    def from_file(cls, path: Path | str) -> "QdrantRAGStore":
        path = Path(path)
        store = cls()
        store.add_documents([(path.name, path.read_text(encoding="utf-8"))])
        return store

    # -- retrieval ---------------------------------------------------------
    def retrieve(self, query: str, k: int = config.TOP_K) -> list[RetrievedChunk]:
        qvec = self.embedder.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )[0].tolist()
        # query_points is the post-1.10 replacement for the deprecated search()
        result = self.client.query_points(
            collection_name=self.collection,
            query=qvec,
            limit=k,
            with_payload=True,
        )
        out: list[RetrievedChunk] = []
        for p in result.points:
            payload = p.payload or {}
            out.append(
                RetrievedChunk(
                    chunk=Chunk(
                        text=payload.get("text", ""),
                        source=payload.get("source", ""),
                        chunk_id=int(payload.get("chunk_id", -1)),
                    ),
                    score=float(p.score),
                )
            )
        return out

    @staticmethod
    def format_context(retrieved: list[RetrievedChunk]) -> str:
        # Re-use the same formatter as the in-memory store - same wire format
        # makes downstream code identical between backends.
        from app.rag import RAGStore
        return RAGStore.format_context(retrieved)
