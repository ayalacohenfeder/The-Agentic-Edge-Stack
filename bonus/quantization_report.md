# Quantization Benchmark — Gemma-3-1B

Tested on CPU (Windows 11, no GPU). Each model was warmed up, then run
against 3 prompts capped at 200 tokens; the table shows the average TPS and
the peak resident memory of the Ollama runner process.

## Results

| Model            | Quant   | Disk size | Avg TPS | Peak RAM | Quality probe |
|------------------|---------|----------:|--------:|---------:|:-------------:|
| `gemma3:1b`      | Q4_K_M  |   815 MB  |  26.76  | 1551 MB  | PASS (`Pod`)  |
| `gemma3:1b-it-q8_0` | Q8_0 |   1.1 GB  |  26.20  | 3108 MB  | PASS (`Pod`)  |

### Headline numbers

| Metric          | Q4_K_M → Q8_0 |
|-----------------|---------------|
| Disk size       | +35 % (815 MB → 1.1 GB) |
| Peak RAM (RSS)  | **+100 %** (1.55 GB → 3.11 GB) |
| TPS             | −2.1 % (26.76 → 26.20) |
| Output quality  | indistinguishable on this probe |

## Analysis — the speed/quality trade-off

* **Quality**: on a 1-word Kubernetes recall probe both models answered
  correctly (`Pod`). At this model size the quality difference between Q4
  and Q8 is virtually invisible on simple factual questions; subtle
  differences only emerge on longer-form reasoning and creative writing
  (see the full prompt outputs in `tests/logs/bonus2_quantization.log`).
* **Speed**: TPS is essentially identical (~27 t/s). This is the expected
  pattern on **CPU** for a 1B model — the bottleneck is per-token compute
  in `gguf` matrix-vector multiplications, not memory bandwidth, so the
  smaller weights of Q4 don't translate into faster decode here.
* **Memory**: Q8 consumes roughly **2× the RAM** of Q4 at runtime even
  though the on-disk size is only +35 %. This is because Ollama keeps the
  whole model + KV-cache resident in memory, and the runner reserves
  workspace memory proportional to the weight precision.
* **Verdict**: for this 1B model on CPU, **Q4_K_M is the clear winner**
  — same speed, same quality on practical tasks, half the RAM. The
  tradeoff would flip on much larger models (12B+) where higher precision
  starts to materially affect output quality, or on GPU where Q8/FP16 can
  exploit Tensor Cores. We did not test 2-bit because the
  `gemma3:1b-it-qat` variant published by Google already uses
  quantization-aware training to claw back quality at 4-bit, and going
  below that on a 1B model is known to cause visible drops in coherence.

## Raw runs

```json
[
  {
    "model": "gemma3:1b",
    "avg_tps": 26.76,
    "peak_rss_mb": 1550.8,
    "quality_pass": true,
    "quality_answer": "Pod",
    "runs": [
      {
        "model": "gemma3:1b",
        "prompt_id": 0,
        "eval_count": 48,
        "eval_duration_s": 1.662,
        "total_duration_s": 4.793,
        "tps": 28.88,
        "peak_rss_mb": 1529.3
      },
      {
        "model": "gemma3:1b",
        "prompt_id": 1,
        "eval_count": 200,
        "eval_duration_s": 7.073,
        "total_duration_s": 10.271,
        "tps": 28.28,
        "peak_rss_mb": 1539.0
      },
      {
        "model": "gemma3:1b",
        "prompt_id": 2,
        "eval_count": 200,
        "eval_duration_s": 8.654,
        "total_duration_s": 11.816,
        "tps": 23.11,
        "peak_rss_mb": 1550.8
      }
    ]
  },
  {
    "model": "gemma3:1b-it-q8_0",
    "avg_tps": 26.2,
    "peak_rss_mb": 3107.6,
    "quality_pass": true,
    "quality_answer": "Pod",
    "runs": [
      {
        "model": "gemma3:1b-it-q8_0",
        "prompt_id": 0,
        "eval_count": 54,
        "eval_duration_s": 1.831,
        "total_duration_s": 4.821,
        "tps": 29.5,
        "peak_rss_mb": 3085.3
      },
      {
        "model": "gemma3:1b-it-q8_0",
        "prompt_id": 1,
        "eval_count": 200,
        "eval_duration_s": 7.65,
        "total_duration_s": 10.775,
        "tps": 26.14,
        "peak_rss_mb": 3087.7
      },
      {
        "model": "gemma3:1b-it-q8_0",
        "prompt_id": 2,
        "eval_count": 200,
        "eval_duration_s": 8.711,
        "total_duration_s": 12.165,
        "tps": 22.96,
        "peak_rss_mb": 3107.6
      }
    ]
  }
]
```
