"""
REST API for RAG Pi — identical endpoints to the Mac version.

Endpoints:
    POST /api/chat          — send message, get answer
    POST /api/upload        — upload and index a file
    GET  /api/documents     — list indexed documents
    DELETE /api/documents   — clear all data
    GET  /api/stats         — system info + backend type
    GET  /api/health        — health check

Usage from any device on the same WiFi:
    curl -X POST http://<pi-ip>:7860/api/chat \
         -H "Content-Type: application/json" \
         -d '{"message": "When is Rohit working Thursday?"}'
"""

import shutil
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag_pi.core import RAGChat, PARSERS
from rag_pi.llm_backend import MODELS


class ChatRequest(BaseModel):
    message: str
    keep_history: bool = True

class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    route: str
    table_used: Optional[str] = None

class UploadResponse(BaseModel):
    file: str
    status: str
    chunks: int
    table_shape: Optional[list[int]] = None

class StatsResponse(BaseModel):
    chunks: int
    tables: int
    documents: int
    model: str
    model_desc: str
    backend: str


def create_api(bot: RAGChat) -> FastAPI:
    api = FastAPI(
        title="RAG Pi API",
        version="0.1.0",
        description="Raspberry Pi 5 document Q&A with Hailo AI HAT+ 2 support.",
    )

    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @api.get("/api/health")
    def health():
        return {"status": "ok", "backend": bot.backend_name}

    @api.get("/api/stats", response_model=StatsResponse)
    def stats():
        return bot.stats()

    @api.post("/api/chat", response_model=ChatResponse)
    def chat(req: ChatRequest):
        if not req.message.strip():
            raise HTTPException(400, "Empty message")
        return bot.chat(req.message, keep_history=req.keep_history)

    @api.post("/api/upload", response_model=UploadResponse)
    async def upload(file: UploadFile = File(...)):
        ext = Path(file.filename).suffix.lower()
        if ext not in PARSERS:
            raise HTTPException(400, f"Unsupported: {ext}. Supported: {list(PARSERS.keys())}")

        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        try:
            return bot.add_file(tmp_path, file.filename)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    @api.get("/api/documents")
    def list_docs():
        return {"documents": bot.list_documents()}

    @api.delete("/api/documents")
    def clear_docs():
        bot.clear()
        return {"status": "cleared"}

    @api.post("/api/clear_history")
    def clear_history():
        bot.clear_history()
        return {"status": "history_cleared"}

    return api
