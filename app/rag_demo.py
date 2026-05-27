"""End-to-end RAG demo: query -> retrieval -> LLM answer.

Run as the Part 2 deliverable test log:
    python -m app.rag_demo > tests/logs/part2_rag_demo.log
"""

from __future__ import annotations

import sys
import time

from app import config
from app.llm import complete
from app.rag import RAGStore


PROMPT_TEMPLATE = """You are a helpful Kubernetes assistant. Answer the user's question
using ONLY the context below. If the context is insufficient, say so honestly.

# Context
{context}

# Question
{question}

# Answer
"""


SAMPLE_QUERIES = [
    "What is a Pod and how does it relate to containers?",
    "How does Kubernetes scale my application based on CPU usage?",
    "What is the difference between a liveness probe and a readiness probe?",
    "How do I securely store database passwords for my application?",
]


def run_query(store: RAGStore, question: str) -> None:
    print("=" * 78)
    print(f"USER QUERY: {question}")
    print("=" * 78)

    t0 = time.perf_counter()
    hits = store.retrieve(question, k=config.TOP_K)
    retrieve_ms = (time.perf_counter() - t0) * 1000

    print(f"\n[retrieved {len(hits)} chunks in {retrieve_ms:.1f}ms]\n")
    for i, r in enumerate(hits, 1):
        snippet = r.chunk.text.strip().replace("\n", " ")
        if len(snippet) > 220:
            snippet = snippet[:220] + " ..."
        print(f"  ({i}) score={r.score:.3f}  {r.chunk.source}#{r.chunk.chunk_id}")
        print(f"      {snippet}")

    context = store.format_context(hits)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)

    t1 = time.perf_counter()
    answer = complete(prompt)
    gen_s = time.perf_counter() - t1

    print(f"\n[LLM answered in {gen_s:.1f}s]")
    print("-" * 78)
    print(answer)
    print()


def main() -> int:
    print("[rag_demo] building index...", file=sys.stderr)
    store = RAGStore.from_file(config.DEFAULT_CORPUS)
    for q in SAMPLE_QUERIES:
        run_query(store, q)
    return 0


if __name__ == "__main__":
    sys.exit(main())
