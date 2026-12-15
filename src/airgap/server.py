"""Offline HTTP service: FastAPI + a one-page web UI.

    GET  /            web page
    GET  /health      {"status": "ok", ...}
    POST /ask         {"question": "...", "mode": "rag" | "agent"}

create_app() takes already-built components so tests can pass fakes; build_app() wires the real ones
(retriever, llama.cpp server, read-only SQL) from environment variables."""
import os
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

STATIC = Path(__file__).with_name("static")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    mode: str = Field(default="rag", pattern="^(rag|agent)$")


def create_app(assistant, agent=None, chunks=None, info=None):
    app = FastAPI(title="Airgap RAG", version="0.5", docs_url="/docs", redoc_url=None)
    lock = threading.Lock()          # one llama.cpp slot: answer one question at a time
    started = time.time()

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text()

    @app.get("/health")
    def health():
        return {"status": "ok", "agent": agent is not None, "uptime_s": round(time.time() - started), **(info or {})}

    @app.post("/ask")
    def ask(req: AskRequest):
        if req.mode == "agent" and agent is None:
            raise HTTPException(400, "agent mode is not available (no mission-log database)")
        with lock:
            if req.mode == "agent":
                r = agent.ask(req.question)
                return {"mode": "agent", "question": r["question"], "answer": r["answer"], "refused": r["refused"],
                        "sources": r["manual_citations"], "steps": r["steps"], "queries": r["queries"],
                        "seconds": r["seconds"]}
            r = assistant.ask(req.question)
            passages = []
            if chunks is not None:
                for n, i in enumerate(r["passage_ids"], 1):
                    c = chunks[i]
                    passages.append({"n": n, "cite": c["cite"], "section": c.get("section") or "", "text": c["text"]})
            return {"mode": "rag", "question": r["question"], "answer": r["answer"], "refused": r["refused"],
                    "refused_by": ("retrieval score" if r["gate"] else "model") if r["refused"] else None,
                    "sources": r["citations"], "passages": passages,
                    "seconds": round(r["retrieval_s"] + r["llm_s"], 1)}

    return app


def build_app():
    """Real components. Paths come from the environment so the same code runs on the host and in Docker."""
    from .agent import Agent
    from .answer import Assistant
    from .llm import LlamaServer
    from .retrieve import Retriever, load_chunks
    from .sqltool import ReadOnlySQL

    model = os.environ.get("AIRGAP_MODEL", "models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
    db = os.environ.get("AIRGAP_DB", "data/mission_logs.db")
    chunks = load_chunks()
    ret = Retriever(chunks, emb_cache=os.environ.get("AIRGAP_EMB", "outputs/emb_bge-small_hdr.npy"))
    llm = LlamaServer(model, ctx=8192, jinja=True, log=os.environ.get("AIRGAP_LLAMA_LOG", "outputs/llama-server.log"))
    agent = Agent(ret, ReadOnlySQL(db), llm) if os.path.exists(db) else None
    app = create_app(Assistant(ret, llm), agent, chunks,
                     info={"model": os.path.basename(model), "chunks": len(chunks)})
    app.router.on_shutdown.append(llm.close)
    return app
