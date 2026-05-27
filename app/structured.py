"""
Bonus 1 deliverable: Structured Pydantic output via Ollama's `format` parameter.

How it works
------------
Ollama 0.5+ supports passing a JSON Schema in the request body. When set,
Ollama uses grammar-constrained sampling so the model can ONLY emit tokens
that keep the output valid against the schema. Combined with Pydantic for
validation, we get end-to-end type-safe LLM outputs.

If the local Ollama install does not support `format` (older versions) we
fall back to a "prompt + parse + Pydantic.model_validate_json" approach,
which is less reliable but works on any model.
"""

from __future__ import annotations

import json
import re

import httpx
from pydantic import ValidationError

from app import config
from app.schemas import TopicAnalysis


SYSTEM_INSTRUCTION = """You are an analysis assistant.
Read the user's text and return a JSON object with these fields:
  - topics:   array of up to 5 short topic tags (1-3 words each)
  - sentiment: one of "positive", "neutral", "negative"
  - summary:  one sentence, max 200 characters

Reply with ONLY the JSON object, no markdown fences, no prose.

User text:
{text}

JSON:"""


def _strip_code_fences(s: str) -> str:
    """Some models wrap JSON in ```json ... ``` fences - strip them."""
    s = s.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def analyze(text: str, *, model: str | None = None, timeout: float = 60.0) -> TopicAnalysis:
    """Run topic / sentiment / summary extraction with guaranteed schema match.

    Returns a fully-validated ``TopicAnalysis`` Pydantic object.
    Raises ``pydantic.ValidationError`` if the model output cannot be coerced
    even after the fallback parse - in practice this should never happen with
    Ollama's format-constrained sampling.
    """
    prompt = SYSTEM_INSTRUCTION.format(text=text)
    payload = {
        "model": model or config.LLM_MODEL,
        "prompt": prompt,
        "stream": False,
        # Constrained decoding: forces the model output to match our schema.
        "format": TopicAnalysis.model_json_schema(),
        # temperature=0 for deterministic structured output
        "options": {"temperature": 0.0},
    }

    url = f"{config.OLLAMA_HOST.rstrip('/')}/api/generate"
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        raw = resp.json().get("response", "").strip()

    cleaned = _strip_code_fences(raw)

    try:
        return TopicAnalysis.model_validate_json(cleaned)
    except ValidationError:
        # Final guard: try to locate the first JSON object inside the string.
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if not match:
            raise
        return TopicAnalysis.model_validate_json(match.group(0))


# ---------------------------------------------------------------------------
# CLI demo / test harness
# ---------------------------------------------------------------------------
def _cli() -> int:
    samples = [
        "I love how Kubernetes makes scaling my microservices effortless, "
        "though debugging networking issues is still a pain.",
        "Just deployed our new vector database on K8s - performance is amazing!",
        "The new release broke our CI pipeline and I'm frustrated.",
        "Cluster autoscaler quietly added two nodes when traffic spiked.",
    ]
    for s in samples:
        print("=" * 78)
        print("INPUT:", s)
        analysis = analyze(s)
        print("OUTPUT (validated TopicAnalysis):")
        print(json.dumps(analysis.model_dump(), indent=2, ensure_ascii=False))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
