"""
Part 4 deliverable: FastAPI app exposing the agent over HTTP + SSE.

Endpoints:
    GET  /              - tiny HTML demo page (manual smoke-test)
    GET  /health        - liveness probe (also used by the K8s bonus)
    POST /chat          - blocking JSON response
    POST /chat/stream   - SSE token streaming   <-- main deliverable
    POST /analyze       - Bonus 1: structured output (Pydantic)

Run locally:
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from sse_starlette.sse import EventSourceResponse

from app import config
from app.logging_config import setup_logging
from app.native_agent import NativeAgent
from app.schemas import ChatRequest, ChatResponse, RetrievedChunkOut

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan: build the agent (and warm up the RAG store) once at startup.
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    logger.info("building RAG store + native agent...")
    app.state.agent = NativeAgent()
    logger.info("ready. model=%s ollama=%s backend=%s",
                config.LLM_MODEL, config.OLLAMA_HOST, config.VECTOR_BACKEND)
    yield
    logger.info("shutdown complete")


app = FastAPI(
    title="Agentic Edge Stack",
    description="Local LLM + RAG + agent + SSE streaming.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Health / index
# ---------------------------------------------------------------------------
@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "model": config.LLM_MODEL}


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    """A tiny browser-side SSE client so you can demo the stream without curl."""
    return """<!doctype html>
<html><head><meta charset=utf-8><title>Agentic Edge - Demo</title>
<style>
 body{font-family:system-ui;max-width:780px;margin:2rem auto;padding:0 1rem}
 textarea{width:100%;height:80px;font-size:1rem}
 button{padding:.5rem 1rem;font-size:1rem;margin-top:.5rem}
 #out{white-space:pre-wrap;background:#111;color:#0f0;padding:1rem;
      border-radius:8px;min-height:120px;margin-top:1rem;font-family:monospace}
 .meta{color:#888;font-size:.85rem;margin-top:.5rem}
</style></head>
<body>
 <h2>Agentic Edge Stack - SSE demo</h2>
 <textarea id=q placeholder="Ask about Kubernetes..."
   >How does an Ingress route HTTPS traffic to different Services?</textarea>
 <br><button onclick="ask()">Ask (stream)</button>
 <div class=meta id=meta></div>
 <div id=out></div>
<script>
async function ask(){
  const q = document.getElementById('q').value;
  const out = document.getElementById('out');
  const meta = document.getElementById('meta');
  out.textContent = ''; meta.textContent = '[connecting...]\\n';
  const stages = {routing: '[stage] thinking: deciding if I need to search...',
                  retrieving: '[stage] thinking: searching the knowledge base...',
                  generating: '[stage] thinking: generating the answer...'};
  try {
    const resp = await fetch('/chat/stream', {
      method:'POST', headers:{'content-type':'application/json'},
      body: JSON.stringify({message: q})
    });
    if(!resp.ok){ meta.textContent = `HTTP ${resp.status}: ${await resp.text()}`; return; }
    meta.textContent = '';
    const reader = resp.body.getReader(); const dec = new TextDecoder();
    let buf = '';
    while(true){
      const {value, done} = await reader.read(); if(done) break;
      // Normalize CRLF (Windows) and CR-only to LF so we can split on \\n\\n.
      buf += dec.decode(value, {stream:true}).replace(/\\r\\n/g, '\\n').replace(/\\r/g, '\\n');
      let idx;
      while((idx = buf.indexOf('\\n\\n')) !== -1){
        const block = buf.slice(0, idx); buf = buf.slice(idx+2);
        const evMatch = /event:\\s*(\\w+)/.exec(block);
        const dataMatch = /data:\\s*(.+)/s.exec(block);
        if(!evMatch || !dataMatch) continue;
        const ev = evMatch[1]; const data = JSON.parse(dataMatch[1]);
        if(ev === 'token') out.textContent += data.text;
        else if(ev === 'thinking') meta.textContent += (stages[data.stage] || `[thinking] ${data.stage}`) + '\\n';
        else meta.textContent += `[${ev}] ${JSON.stringify(data).slice(0, 200)}\\n`;
      }
    }
    meta.textContent += '[stream closed]\\n';
  } catch(err) {
    meta.textContent = 'ERROR: ' + err.message;
    console.error(err);
  }
}
</script>
</body></html>"""


# ---------------------------------------------------------------------------
# /chat - blocking JSON
# ---------------------------------------------------------------------------
@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    if req.stream:
        raise HTTPException(status_code=400,
                            detail="Use /chat/stream for streaming responses.")
    agent: NativeAgent = app.state.agent
    trace = agent.run(req.message)
    return ChatResponse(
        answer=trace.answer,
        route=trace.route,           # type: ignore[arg-type]
        tool_called=trace.tool_called,
        retrieved=[
            RetrievedChunkOut(
                score=r.score, source=r.chunk.source,
                chunk_id=r.chunk.chunk_id, text=r.chunk.text,
            )
            for r in trace.retrieved
        ],
    )


# ---------------------------------------------------------------------------
# /chat/stream - SSE streaming
# ---------------------------------------------------------------------------
@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    agent: NativeAgent = app.state.agent

    async def event_gen() -> AsyncIterator[dict]:
        # Each yield becomes one SSE frame: event:<name>\ndata:<json>\n\n
        async for event_name, payload in agent.run_astream(req.message):
            if event_name == "token":
                yield {"event": "token", "data": json.dumps({"text": payload})}
            else:
                yield {"event": event_name, "data": json.dumps(payload)}

    # sse-starlette handles flushing + the `: keep-alive` comments for us.
    return EventSourceResponse(event_gen())


# ---------------------------------------------------------------------------
# Bonus 1: /analyze - structured Pydantic output (format-constrained decoding)
# ---------------------------------------------------------------------------
from app.structured import analyze as _analyze  # noqa: E402
from app.schemas import TopicAnalysis  # noqa: E402


@app.post("/analyze", response_model=TopicAnalysis)
async def analyze(req: ChatRequest) -> TopicAnalysis:
    return _analyze(req.message)
