# Agentic Edge Stack

A locally-hosted, high-performance AI assistant. A small instruction-tuned
LLM (Gemma-3-1B, 4-bit) serves as the "brain"; a sentence-transformer +
FAISS provides domain knowledge over a Kubernetes corpus; an agent decides
on every turn whether to call the RAG tool or answer directly; and the
whole thing is exposed as a FastAPI app with token-level SSE streaming.

> Submitted as the **Machine Learning Systems Engineer Assessment**.

---

## Architecture at a glance

```
        ┌─────────────────────────────────────────────────────────────┐
        │  HTTP Client (browser / curl / your app)                    │
        └─────────────────────────────────────────────────────────────┘
                      │  POST /chat/stream  (SSE)
                      ▼
        ┌─────────────────────────────────────────────────────────────┐
        │  FastAPI  (app/main.py)            Part 4                   │
        │   • /health   /chat   /chat/stream (SSE)   /analyze         │
        └─────────────────────────────────────────────────────────────┘
                      │
                      ▼
        ┌─────────────────────────────────────────────────────────────┐
        │  Native Agent  (app/native_agent.py)        Part 3          │
        │      ┌─────────────────────────────────────────┐            │
        │      │  Router LLM call: KNOWLEDGE / DIRECT?   │            │
        │      └──────────────┬──────────────────────────┘            │
        │             KNOWLEDGE │   DIRECT                            │
        │                     ▼     ▼                                 │
        │             RAG tool      answer prompt                     │
        └──────────────┬──────────────────────────────────────────────┘
                       │                       ▲
                       ▼                       │
        ┌────────────────────────────┐   ┌────────────────────────┐
        │ RAGStore (FAISS, in-mem)   │   │  Ollama: gemma3:1b     │
        │  • MiniLM embeddings       │   │   • Q4_K_M, 815 MB     │
        │  • IndexFlatIP cosine sim  │   │   • localhost:11434    │
        │       Part 2               │   │      Part 1            │
        └────────────────────────────┘   └────────────────────────┘

           Bonus 3 swap-in:                Bonus 2 measured:
           Qdrant on Kubernetes            Q4_K_M vs Q8_0
```

| Layer        | Choice                           | Why                                                                                       |
|--------------|----------------------------------|-------------------------------------------------------------------------------------------|
| LLM          | `gemma3:1b` (Q4_K_M, 815 MB)     | Google, recent, instruction-tuned, fits on CPU, ~27 TPS on a laptop.                      |
| Inference    | **Ollama**                       | Single-binary install, OpenAI-compatible REST API, native `format`-constrained decoding.  |
| Embeddings   | `all-MiniLM-L6-v2` (384-dim)     | Small, fast on CPU, strong on short-passage retrieval.                                    |
| Vector store | **FAISS** (`IndexFlatIP`)        | Exact cosine search, perfect for the small corpus; swappable for Qdrant on K8s (Bonus 3). |
| Agent        | **Native router loop** + LangChain ReAct | Native loop is bulletproof on a 1B model; LangChain version included for framework parity. |
| API          | **FastAPI + sse-starlette**      | Async-native, Pydantic validation built-in, easy SSE.                                     |

---

## What's in each part

| Part | Deliverable                                                                                                            | Where to find it                                                                                                                                          |
|------|------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1    | Local LLM deployment + verification.                                                                                   | `docker-compose.yml`, `scripts/deploy*.{ps1,sh}`, `scripts/verify.py`, log: `tests/logs/part1_verify.log`                                                  |
| 2    | In-memory RAG.                                                                                                         | `data/kubernetes_docs.md`, `app/rag.py`, `app/rag_demo.py`, log: `tests/logs/part2_rag_demo.log`                                                           |
| 3    | Agentic orchestrator (RAG-as-tool).                                                                                    | `app/agent.py` (LangChain ReAct), `app/native_agent.py` (router loop), logs: `tests/logs/part3_*.log`                                                      |
| 4    | FastAPI + SSE streaming.                                                                                               | `app/main.py`, `app/schemas.py`, logs: `tests/logs/part4_*.log`                                                                                            |
| 5.1  | Pydantic structured output.                                                                                            | `app/structured.py`, `app/schemas.py::TopicAnalysis`, `POST /analyze`, log: `tests/logs/bonus1_structured.log`                                             |
| 5.2  | Quantization perf comparison (Q4 vs Q8).                                                                               | `bonus/quantization_benchmark.py`, report: `bonus/quantization_report.md`                                                                                  |
| 5.3  | Vector DB on Kubernetes.                                                                                               | `bonus/k8s/*.yaml`, `app/qdrant_store.py`, switch via `VECTOR_BACKEND=qdrant`, docs: `bonus/k8s/README.md`                                                  |

---

## Quick start (Windows / PowerShell)

```powershell
# 1. Install + start Ollama, pull the 1B Gemma model.
pwsh ./scripts/deploy_native.ps1
# (alternative, if you have Docker Desktop running):  pwsh ./scripts/deploy.ps1

# 2. Install Python deps
python -m pip install -r requirements.txt

# 3. Smoke test the LLM
python scripts/verify.py

# 4. Try the RAG pipeline
python -m app.rag "What is a Pod?"
python -m app.rag_demo

# 5. Try the agent
python -m app.native_agent

# 6. Run the API
uvicorn app.main:app --host 127.0.0.1 --port 8000
# then open http://127.0.0.1:8000 for the demo UI
```

### Linux / macOS

```bash
chmod +x scripts/deploy.sh
./scripts/deploy.sh               # uses docker compose
python -m pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## API reference

### `GET /health`
```bash
curl -s localhost:8000/health
# {"status":"ok","model":"gemma3:1b"}
```

### `POST /chat`  (blocking JSON)
```bash
curl -s -X POST localhost:8000/chat -H 'content-type: application/json' \
     -d '{"message":"What is a Pod in Kubernetes?"}'
```
Returns `ChatResponse(answer, route, tool_called, retrieved[])`.

### `POST /chat/stream`  (Server-Sent Events) — main deliverable
```bash
curl -N -X POST localhost:8000/chat/stream -H 'content-type: application/json' \
     -d '{"message":"How does an Ingress route HTTPS traffic?"}'
```
Streams four event types: `route` → `retrieved` → `token` × N → `done`.
See `tests/logs/part4_chat_stream.log` for a full sample stream.

### `POST /analyze`  (Bonus 1 — structured output)
```bash
curl -s -X POST localhost:8000/analyze -H 'content-type: application/json' \
     -d '{"message":"I love K8s autoscaling but networking is painful."}'
# {"topics":["Kubernetes","Networking","Autoscaling"],"sentiment":"positive","summary":"..."}
```
Schema-validated by Pydantic + grammar-constrained by Ollama (`format` param).

---

## Configuration

All knobs are env vars (see `app/config.py`):

| Variable           | Default                                    | Description                                                |
|--------------------|--------------------------------------------|------------------------------------------------------------|
| `OLLAMA_HOST`      | `http://localhost:11434`                   | Ollama HTTP endpoint                                       |
| `LLM_MODEL`        | `gemma3:1b`                                | Model tag for inference                                    |
| `EMBEDDING_MODEL`  | `sentence-transformers/all-MiniLM-L6-v2`   | Sentence-transformer for embeddings                        |
| `CHUNK_SIZE`       | `500`                                      | Character target per RAG chunk                             |
| `CHUNK_OVERLAP`    | `50`                                       | Overlap between consecutive chunks                         |
| `TOP_K`            | `3`                                        | Number of retrieved chunks per query                       |
| `VECTOR_BACKEND`   | `faiss`                                    | `faiss` (in-memory) or `qdrant` (Bonus 3)                  |
| `QDRANT_URL`       | `http://localhost:6333`                    | Qdrant HTTP endpoint when `VECTOR_BACKEND=qdrant`          |
| `QDRANT_COLLECTION`| `agentic_edge`                             | Qdrant collection name                                     |

---

## Bonus 3: switching to Qdrant on Kubernetes

```bash
# 1. Bring up a local cluster
kind create cluster --name agentic-edge

# 2. Apply everything in one shot
kubectl apply -k bonus/k8s
kubectl -n agentic-edge rollout status statefulset/qdrant --timeout=180s

# 3. Port-forward and run the API against it
kubectl -n agentic-edge port-forward svc/qdrant 6333:6333 &
$env:VECTOR_BACKEND = "qdrant"
uvicorn app.main:app
```

See `bonus/k8s/README.md` for full details on the manifests.

---

## Bonus 2: quantization summary

Full report in `bonus/quantization_report.md`. Headline:

| Model               | Quant  | Disk  | Avg TPS | Peak RAM | Quality       |
|---------------------|--------|------:|--------:|---------:|---------------|
| `gemma3:1b`         | Q4_K_M | 815 MB|  26.76  | 1551 MB  | PASS (`Pod`)  |
| `gemma3:1b-it-q8_0` | Q8_0   | 1.1 GB|  26.20  | 3108 MB  | PASS (`Pod`)  |

On CPU, Q8 doubles RAM for negligible quality gain → **Q4_K_M wins**.

---

## Repository layout

```
agent/
├── README.md                   <-- you are here
├── requirements.txt
├── docker-compose.yml          # Part 1 (Compose deployment)
├── scripts/
│   ├── deploy.ps1              # Part 1 (Compose wrapper)
│   ├── deploy.sh
│   ├── deploy_native.ps1       # Part 1 (native Windows install)
│   └── verify.py               # Part 1 (smoke test)
├── data/
│   └── kubernetes_docs.md      # Part 2 corpus (~7 pages)
├── app/
│   ├── __init__.py
│   ├── config.py               # env-var driven settings
│   ├── llm.py                  # Ollama client (sync/async/streaming)
│   ├── rag.py                  # Part 2 in-memory RAG (FAISS)
│   ├── rag_demo.py             # Part 2 demo harness
│   ├── agent.py                # Part 3 LangChain ReAct agent
│   ├── native_agent.py         # Part 3 native router loop (used by FastAPI)
│   ├── qdrant_store.py         # Bonus 3 Qdrant-backed RAG store
│   ├── structured.py           # Bonus 1 schema-constrained outputs
│   ├── schemas.py              # Pydantic request/response/analysis models
│   └── main.py                 # Part 4 FastAPI app
├── bonus/
│   ├── __init__.py
│   ├── quantization_benchmark.py
│   ├── quantization_report.md
│   └── k8s/
│       ├── README.md
│       ├── kustomization.yaml
│       ├── namespace.yaml
│       ├── qdrant-configmap.yaml
│       ├── qdrant-service.yaml
│       ├── qdrant-statefulset.yaml
│       └── deploy.ps1
└── tests/
    ├── test_chat_payload.json
    └── logs/                   # all interaction traces (commit these!)
        ├── part1_verify.log
        ├── part2_rag_demo.log
        ├── part2_retrieval.log
        ├── part3_agent_trace.log         (LangChain)
        ├── part3_native_agent_trace.log  (native router)
        ├── part4_chat_blocking.log
        ├── part4_chat_stream.log
        ├── bonus1_structured.log
        └── bonus2_quantization.log
```

---

## Design notes worth highlighting

* **Native router loop in Part 3.** The 1B Gemma model is too small to drive
  open-ended ReAct loops reliably (it tends to re-call the tool after seeing
  its observation). A two-step *router → executor* loop sidesteps this
  entirely while still satisfying the assignment ("build a native loop
  using tool-calling decorators"). The LangChain ReAct version is kept for
  framework parity in `app/agent.py`.
* **Constrained decoding for Bonus 1.** Instead of "ask nicely + parse JSON +
  retry on failure", we pass the Pydantic schema to Ollama's `format` field,
  which forces the model to only emit tokens that keep the output valid.
  Combined with `model_validate_json` on the way back out, structured output
  is essentially guaranteed.
* **Backend-agnostic RAG.** `RAGStore` and `QdrantRAGStore` expose the same
  three methods (`add_documents`, `retrieve`, `format_context`), so swapping
  in-memory FAISS for K8s-hosted Qdrant is a single env-var flip.
* **Token-level streaming uses an event-typed SSE protocol**, not raw
  tokens. Clients see `route`, `retrieved`, `token`, `done` events and can
  render a rich UI (e.g. show "🔍 Searching docs..." while RAG runs).
* **Lifespan-scoped agent.** The FastAPI app builds the RAG store and
  embedding model once at startup, not per-request.

---

## Known limitations

* `gemma3:1b` is small; it occasionally gets math wrong (e.g. `12 × 8`)
  and produces terse answers. Bumping to `gemma3:4b` materially improves
  quality at the cost of ~3 GB RAM.
* In-memory FAISS index is rebuilt on every cold start (~8s). For
  production use Qdrant (Bonus 3) so the corpus is persisted.
* The LangChain ReAct path can hit the iteration cap on 1B models; the
  default flow uses the more reliable native router loop.

---

## License & attribution
- Gemma 3 models by Google DeepMind.
- `sentence-transformers/all-MiniLM-L6-v2` by Microsoft (MIT-licensed).
- Qdrant by qdrant.tech (Apache 2.0).
- This project is provided as an assessment submission.
