"""Thin wrapper around the Ollama HTTP API.

Centralising every LLM call here means we have a single place to add things
like retries, telemetry, or model swapping. Used by Parts 2, 3, and 4.
"""

from __future__ import annotations

from typing import AsyncIterator, Iterator

import httpx

from app import config


def _generate_url() -> str:
    return f"{config.OLLAMA_HOST.rstrip('/')}/api/generate"


# ---------------------------------------------------------------------------
# Blocking (used by RAG/agent demo scripts and tests)
# ---------------------------------------------------------------------------
def complete(prompt: str, *, model: str | None = None, timeout: float = 120.0) -> str:
    """One-shot completion. Returns the full string at once."""
    payload = {
        "model": model or config.LLM_MODEL,
        "prompt": prompt,
        "stream": False,
    }
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(_generate_url(), json=payload)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()


def stream(prompt: str, *, model: str | None = None, timeout: float = 120.0) -> Iterator[str]:
    """Yield tokens as they arrive (sync version)."""
    payload = {
        "model": model or config.LLM_MODEL,
        "prompt": prompt,
        "stream": True,
    }
    with httpx.Client(timeout=timeout) as client:
        with client.stream("POST", _generate_url(), json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                import json as _json
                event = _json.loads(line)
                token = event.get("response", "")
                if token:
                    yield token
                if event.get("done"):
                    return


# ---------------------------------------------------------------------------
# Async streaming (used by the FastAPI SSE endpoint in Part 4)
# ---------------------------------------------------------------------------
async def astream(
    prompt: str, *, model: str | None = None, timeout: float = 120.0
) -> AsyncIterator[str]:
    payload = {
        "model": model or config.LLM_MODEL,
        "prompt": prompt,
        "stream": True,
    }
    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream("POST", _generate_url(), json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                import json as _json
                event = _json.loads(line)
                token = event.get("response", "")
                if token:
                    yield token
                if event.get("done"):
                    return
