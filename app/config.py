"""Centralized configuration so every module reads the same values.

Environment variables override defaults, which keeps the code 12-factor friendly
and makes it easy to point at a different Ollama host or a different vector DB
(useful for the K8s bonus in Part 5).
"""

from __future__ import annotations

import os
from pathlib import Path

# --- Paths ---------------------------------------------------------------
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = ROOT_DIR / "data"
LOGS_DIR: Path = ROOT_DIR / "tests" / "logs"
DEFAULT_CORPUS: Path = DATA_DIR / "kubernetes_docs.md"

# --- LLM (Part 1) --------------------------------------------------------
OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
LLM_MODEL: str = os.getenv("LLM_MODEL", "gemma3:1b")

# --- Embeddings & Vector store (Part 2) ----------------------------------
EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))
TOP_K: int = int(os.getenv("TOP_K", "3"))

# --- Vector backend toggle (Bonus 3) -------------------------------------
# Set VECTOR_BACKEND=qdrant to use the K8s-hosted Qdrant instance from
# bonus/k8s/. Defaults to in-memory FAISS for Part 2.
VECTOR_BACKEND: str = os.getenv("VECTOR_BACKEND", "faiss")
QDRANT_URL: str = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION: str = os.getenv("QDRANT_COLLECTION", "agentic_edge")

# --- Logging -------------------------------------------------------------
# DEBUG / INFO / WARNING / ERROR.  Default INFO. Set LOG_LEVEL=DEBUG to see
# per-token timings and library internals during development.
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
