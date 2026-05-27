"""
Part 1 deliverable: Verification script.

Sends a "Hello World" prompt to the locally deployed Ollama server and prints
the response. Exits non-zero on any failure so it can be used in CI.

Usage:
    python scripts/verify.py
    python scripts/verify.py --host http://localhost:11434 --model gemma3:1b
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import httpx


def verify(host: str, model: str, prompt: str, timeout: float) -> int:
    url = f"{host.rstrip('/')}/api/generate"
    payload = {"model": model, "prompt": prompt, "stream": False}

    print(f"[verify] POST {url}")
    print(f"[verify] model = {model}")
    print(f"[verify] prompt = {prompt!r}")

    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPError as exc:
        print(f"[verify] FAIL: HTTP error: {exc}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as exc:
        print(f"[verify] FAIL: invalid JSON: {exc}", file=sys.stderr)
        return 1

    elapsed = time.perf_counter() - t0
    response_text = data.get("response", "").strip()

    if not response_text:
        print("[verify] FAIL: empty response from model", file=sys.stderr)
        print(json.dumps(data, indent=2), file=sys.stderr)
        return 1

    # eval_count = tokens generated, eval_duration is in nanoseconds
    eval_count = data.get("eval_count", 0)
    eval_duration_ns = data.get("eval_duration", 0) or 1
    tps = eval_count / (eval_duration_ns / 1e9) if eval_count else 0.0

    print("-" * 70)
    print("MODEL RESPONSE:")
    print(response_text)
    print("-" * 70)
    print(f"[verify] OK  |  wall={elapsed:.2f}s  tokens={eval_count}  TPS={tps:.1f}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the local Ollama deployment.")
    parser.add_argument("--host", default="http://localhost:11434")
    parser.add_argument("--model", default="gemma3:1b")
    parser.add_argument(
        "--prompt",
        default="Say 'Hello, World!' and nothing else.",
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    return verify(args.host, args.model, args.prompt, args.timeout)


if __name__ == "__main__":
    sys.exit(main())
