"""
Part 3 deliverable (alternative): Native tool-calling loop.

The LangChain ReAct agent in ``agent.py`` is hard for a 1B model to drive
reliably - it tends to loop on the tool. This module implements the same
behaviour with a much simpler, deterministic control flow:

    1. Router LLM call: classify the user query as "KNOWLEDGE" or "DIRECT".
    2. If KNOWLEDGE: call the RAG tool, then call the LLM with the retrieved
       context to produce the final answer.
    3. If DIRECT: call the LLM with no extra context.

Two LLM calls maximum, guaranteed termination, easy to stream (Part 4).
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Iterator

from app import config
from app.llm import astream, complete, stream
from app.rag import RAGStore, RetrievedChunk

logger = logging.getLogger(__name__)


def _build_default_store():
    """Construct the configured vector store.

    Returns an in-memory FAISS ``RAGStore`` (Part 2) or a ``QdrantRAGStore``
    backed by the K8s service from Bonus 3, depending on ``VECTOR_BACKEND``.
    """
    if config.VECTOR_BACKEND.lower() == "qdrant":
        from app.qdrant_store import QdrantRAGStore
        return QdrantRAGStore.from_file(config.DEFAULT_CORPUS)
    return RAGStore.from_file(config.DEFAULT_CORPUS)


# ---------------------------------------------------------------------------
# Step 1: Router prompt - classify the query
# ---------------------------------------------------------------------------
ROUTER_PROMPT = """You are a routing classifier. Decide whether the user's
question requires looking up Kubernetes documentation.

Reply with EXACTLY ONE WORD - either KNOWLEDGE or DIRECT.

Choose KNOWLEDGE for any question about Kubernetes concepts, components,
APIs, or best practices (Pods, Deployments, Services, Ingress, ConfigMaps,
Secrets, Volumes, probes, RBAC, autoscaling, namespaces, StatefulSets,
DaemonSets, etc.).

Choose DIRECT for greetings, small-talk, math, or any other topic.

Question: {question}
Answer:"""


# ---------------------------------------------------------------------------
# Step 2: Final-answer prompts
# ---------------------------------------------------------------------------
RAG_ANSWER_PROMPT = """You are a helpful Kubernetes assistant. Answer the
user's question using ONLY the context below. If the context is insufficient,
say so honestly.

# Context
{context}

# Question
{question}

# Answer
"""

DIRECT_ANSWER_PROMPT = """You are a helpful assistant. Answer the user's
question concisely.

Question: {question}
Answer:"""


# ---------------------------------------------------------------------------
# Trace - what we return to callers (and stream to the user in Part 4)
# ---------------------------------------------------------------------------
@dataclass
class AgentTrace:
    question: str
    route: str = ""  # "KNOWLEDGE" or "DIRECT"
    tool_called: bool = False
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    answer: str = ""
    router_latency_ms: float = 0.0
    retrieve_latency_ms: float = 0.0
    answer_latency_ms: float = 0.0

    def pretty(self) -> str:
        lines = [
            "=" * 78,
            f"USER: {self.question}",
            "-" * 78,
            f"ROUTE: {self.route}    tool_called={self.tool_called}",
            f"router={self.router_latency_ms:.0f}ms  "
            f"retrieve={self.retrieve_latency_ms:.0f}ms  "
            f"answer={self.answer_latency_ms:.0f}ms",
        ]
        if self.retrieved:
            lines.append("-" * 78)
            lines.append("RETRIEVED CHUNKS:")
            for i, r in enumerate(self.retrieved, 1):
                snippet = r.chunk.text.replace("\n", " ")
                if len(snippet) > 180:
                    snippet = snippet[:180] + " ..."
                lines.append(
                    f"  ({i}) score={r.score:.3f}  "
                    f"{r.chunk.source}#{r.chunk.chunk_id}: {snippet}"
                )
        lines.append("-" * 78)
        lines.append(f"FINAL ANSWER: {self.answer}")
        lines.append("=" * 78)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Agent (singleton-ish - the RAG store is expensive to build)
# ---------------------------------------------------------------------------
class NativeAgent:
    def __init__(self, rag_store=None) -> None:
        self._store = rag_store if rag_store is not None else _build_default_store()

    # -- Step 1 ------------------------------------------------------------
    def _route(self, question: str) -> tuple[str, float]:
        logger.debug("routing question: %r", question)
        t0 = time.perf_counter()
        raw = complete(ROUTER_PROMPT.format(question=question)).strip().upper()
        latency_ms = (time.perf_counter() - t0) * 1000
        route = "KNOWLEDGE" if raw.startswith("KNOWLEDGE") else "DIRECT"
        logger.info("router decision: %s (latency=%.0fms)", route, latency_ms)
        return route, latency_ms

    # -- Step 2 ------------------------------------------------------------
    def _retrieve(self, question: str) -> tuple[list[RetrievedChunk], float]:
        t0 = time.perf_counter()
        hits = self._store.retrieve(question, k=config.TOP_K)
        latency_ms = (time.perf_counter() - t0) * 1000
        top = hits[0].score if hits else 0.0
        logger.info(
            "retrieved %d chunks (latency=%.0fms, top_score=%.3f)",
            len(hits), latency_ms, top,
        )
        return hits, latency_ms

    def _build_final_prompt(
        self, question: str, hits: list[RetrievedChunk]
    ) -> str:
        if hits:
            return RAG_ANSWER_PROMPT.format(
                context=self._store.format_context(hits), question=question
            )
        return DIRECT_ANSWER_PROMPT.format(question=question)

    # -- Blocking ----------------------------------------------------------
    def run(self, question: str) -> AgentTrace:
        trace = AgentTrace(question=question)
        trace.route, trace.router_latency_ms = self._route(question)
        if trace.route == "KNOWLEDGE":
            trace.tool_called = True
            trace.retrieved, trace.retrieve_latency_ms = self._retrieve(question)
        prompt = self._build_final_prompt(question, trace.retrieved)
        t0 = time.perf_counter()
        trace.answer = complete(prompt)
        trace.answer_latency_ms = (time.perf_counter() - t0) * 1000
        return trace

    # -- Streaming (used by Part 4) ----------------------------------------
    def run_stream(self, question: str) -> Iterator[tuple[str, dict | str]]:
        """Yield (event_name, payload) tuples so the API layer can decide what
        to forward to the client. Events:
            ("route",    {"route": "KNOWLEDGE", "latency_ms": ...})
            ("retrieved", {"chunks": [...]})
            ("token",    "next token from the LLM")
            ("done",     {})
        """
        route, router_ms = self._route(question)
        yield "route", {"route": route, "latency_ms": router_ms}

        hits: list[RetrievedChunk] = []
        if route == "KNOWLEDGE":
            hits, retr_ms = self._retrieve(question)
            yield "retrieved", {
                "latency_ms": retr_ms,
                "chunks": [
                    {
                        "score": r.score,
                        "source": r.chunk.source,
                        "chunk_id": r.chunk.chunk_id,
                        "text": r.chunk.text,
                    }
                    for r in hits
                ],
            }

        prompt = self._build_final_prompt(question, hits)
        for tok in stream(prompt):
            yield "token", tok
        yield "done", {}

    async def run_astream(self, question: str) -> AsyncIterator[tuple[str, dict | str]]:
        # Emit a "thinking" event immediately so the UI has something to show
        # while the router LLM call runs (~5s on CPU for a 1B model).
        yield "thinking", {"stage": "routing"}
        route, router_ms = self._route(question)
        yield "route", {"route": route, "latency_ms": router_ms}

        hits: list[RetrievedChunk] = []
        if route == "KNOWLEDGE":
            yield "thinking", {"stage": "retrieving"}
            hits, retr_ms = self._retrieve(question)
            yield "retrieved", {
                "latency_ms": retr_ms,
                "chunks": [
                    {
                        "score": r.score,
                        "source": r.chunk.source,
                        "chunk_id": r.chunk.chunk_id,
                        "text": r.chunk.text,
                    }
                    for r in hits
                ],
            }

        yield "thinking", {"stage": "generating"}
        prompt = self._build_final_prompt(question, hits)
        async for tok in astream(prompt):
            yield "token", tok
        yield "done", {}


# ---------------------------------------------------------------------------
# CLI / demo
# ---------------------------------------------------------------------------
def _cli() -> int:
    from app.logging_config import setup_logging
    setup_logging()

    demo_queries = [
        "Hello! Who are you?",
        "What is 12 multiplied by 8?",
        "Explain the difference between a Deployment and a StatefulSet in Kubernetes.",
        "How does an Ingress route HTTPS traffic to different services?",
        "How do I securely store database passwords for my application?",
    ]
    logger.info("building native agent...")
    agent = NativeAgent()
    for q in demo_queries:
        trace = agent.run(q)
        print(trace.pretty())
        print()
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
