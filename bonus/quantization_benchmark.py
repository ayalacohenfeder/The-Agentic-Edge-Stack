"""
Bonus 2 deliverable: Quantization performance benchmark.

Measures, for each Ollama model variant under test:
    * Tokens per second (TPS) - LLM decode speed
    * Peak RSS memory used by the ollama_llama_server child process
    * A short qualitative quality probe (does the model still answer correctly?)

Usage (from the project root):
    # Make sure the variants you want to test have been pulled, e.g.:
    #   ollama pull gemma3:1b           # default = Q4_K_M
    #   ollama pull gemma3:1b-it-q8_0   # 8-bit
    python -m bonus.quantization_benchmark
    python -m bonus.quantization_benchmark --models gemma3:1b gemma3:1b-it-q8_0
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass

import httpx
import psutil

from app import config


# Three diverse prompts give us a more representative average.
BENCHMARK_PROMPTS = [
    "Explain what a Kubernetes Pod is in two sentences.",
    "List five common reasons a Pod might be stuck in CrashLoopBackOff.",
    "Write a short Python function that returns the nth Fibonacci number.",
]

# Quality probe: a question with a known correct answer.
QUALITY_PROBE = ("What is the smallest deployable unit in Kubernetes? "
                 "Reply with one word.")
QUALITY_EXPECTED_SUBSTRINGS = ("pod", "Pod", "POD")


@dataclass
class RunResult:
    model: str
    prompt_id: int
    eval_count: int
    eval_duration_s: float
    total_duration_s: float
    tps: float
    peak_rss_mb: float


@dataclass
class ModelReport:
    model: str
    avg_tps: float
    peak_rss_mb: float
    quality_pass: bool
    quality_answer: str
    runs: list[RunResult]


# ---------------------------------------------------------------------------
# Process discovery
# ---------------------------------------------------------------------------
def _find_ollama_runner_pids() -> list[int]:
    """The child processes that actually run the model are named
    ``ollama-runner`` (Linux) or ``ollama_llama_server.exe`` (Windows).
    We sample memory across all of them and sum, in case Ollama keeps
    multiple variants loaded.
    """
    pids: list[int] = []
    for p in psutil.process_iter(attrs=["pid", "name"]):
        name = (p.info["name"] or "").lower()
        if "ollama" in name and ("runner" in name or "llama" in name or "server" in name):
            if p.info["pid"] != psutil.Process().pid:
                pids.append(p.info["pid"])
    return pids


class RSSWatcher:
    """Background thread that polls the runner processes' RSS at 10Hz."""

    def __init__(self, interval: float = 0.1) -> None:
        self.interval = interval
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "RSSWatcher":
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)

    def _loop(self) -> None:
        while not self._stop.is_set():
            total = 0
            for pid in _find_ollama_runner_pids():
                try:
                    total += psutil.Process(pid).memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            if total > self.peak_bytes:
                self.peak_bytes = total
            time.sleep(self.interval)

    @property
    def peak_mb(self) -> float:
        return self.peak_bytes / (1024 * 1024)


# ---------------------------------------------------------------------------
# Single inference call
# ---------------------------------------------------------------------------
def _generate(model: str, prompt: str, timeout: float = 240.0) -> dict:
    url = f"{config.OLLAMA_HOST.rstrip('/')}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 200},
    }
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        return resp.json()


def _warmup(model: str) -> None:
    print(f"   [warmup] loading {model} into memory...", file=sys.stderr)
    _generate(model, "Say OK.")


# ---------------------------------------------------------------------------
# Per-model benchmark
# ---------------------------------------------------------------------------
def benchmark_model(model: str) -> ModelReport:
    print(f"\n>>> Benchmarking model: {model}")
    _warmup(model)

    runs: list[RunResult] = []
    for i, prompt in enumerate(BENCHMARK_PROMPTS):
        with RSSWatcher() as watch:
            t0 = time.perf_counter()
            data = _generate(model, prompt)
            wall = time.perf_counter() - t0

        eval_count = int(data.get("eval_count", 0))
        eval_duration_s = (data.get("eval_duration", 0) or 0) / 1e9
        tps = eval_count / eval_duration_s if eval_duration_s > 0 else 0.0
        runs.append(
            RunResult(
                model=model,
                prompt_id=i,
                eval_count=eval_count,
                eval_duration_s=round(eval_duration_s, 3),
                total_duration_s=round(wall, 3),
                tps=round(tps, 2),
                peak_rss_mb=round(watch.peak_mb, 1),
            )
        )
        print(f"   prompt {i}: {tps:6.2f} TPS  peak_rss={watch.peak_mb:6.1f} MB  "
              f"eval_count={eval_count}")

    avg_tps = round(sum(r.tps for r in runs) / len(runs), 2)
    peak = round(max(r.peak_rss_mb for r in runs), 1)

    # Quality probe
    probe = _generate(model, QUALITY_PROBE)
    quality_answer = probe.get("response", "").strip()
    quality_pass = any(s in quality_answer for s in QUALITY_EXPECTED_SUBSTRINGS)
    print(f"   quality probe: {'PASS' if quality_pass else 'FAIL'}  -> {quality_answer!r}")

    return ModelReport(
        model=model,
        avg_tps=avg_tps,
        peak_rss_mb=peak,
        quality_pass=quality_pass,
        quality_answer=quality_answer,
        runs=runs,
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def _render_table(reports: list[ModelReport]) -> str:
    head = (
        "| Model | Avg TPS | Peak RAM (MB) | Quality probe | Probe answer |\n"
        "|---|---:|---:|---|---|"
    )
    rows = [head]
    for r in reports:
        rows.append(
            f"| `{r.model}` | {r.avg_tps:.2f} | {r.peak_rss_mb:.1f} | "
            f"{'PASS' if r.quality_pass else 'FAIL'} | {r.quality_answer[:60]!r} |"
        )
    return "\n".join(rows)


def _ensure_model_present(model: str) -> bool:
    try:
        out = subprocess.check_output(["ollama", "list"], text=True)
        return any(line.split()[:1] == [model] for line in out.splitlines()[1:])
    except (subprocess.CalledProcessError, FileNotFoundError):
        return True  # assume present, let the API tell us otherwise


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["gemma3:1b", "gemma3:1b-it-q8_0"],
        help="Ollama model tags to benchmark. Pull them first with `ollama pull`.",
    )
    parser.add_argument("--out", default="bonus/quantization_report.md")
    args = parser.parse_args()

    reports: list[ModelReport] = []
    for m in args.models:
        if not _ensure_model_present(m):
            print(f"!! skipping {m} - not pulled. Run: ollama pull {m}", file=sys.stderr)
            continue
        reports.append(benchmark_model(m))

    if not reports:
        print("No models benchmarked.", file=sys.stderr)
        return 1

    table = _render_table(reports)
    summary = (
        "# Quantization Benchmark - Gemma-3-1B\n\n"
        f"Tested on CPU. Each model was warmed up, then run against "
        f"{len(BENCHMARK_PROMPTS)} prompts; the table shows the average TPS and "
        "the peak resident memory of the Ollama runner process.\n\n"
        f"{table}\n\n"
        "## Raw runs\n\n```json\n"
        + json.dumps([asdict(r) for r in reports], indent=2)
        + "\n```\n"
    )
    print("\n" + "=" * 72)
    print(summary)

    out_path = args.out
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(summary)
    print(f"\nReport written to {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
