"""
REST API for RAG Chat — mount in any ASGI app or run standalone.

Endpoints:
    POST /api/chat          — send message, get answer
    POST /api/upload         — upload and index a file
    GET  /api/documents     — list indexed documents
    DELETE /api/documents   — clear all data
    GET  /api/stats         — system info
    GET  /api/health        — health check

Usage from any app:
    curl -X POST http://localhost:7860/api/chat \
         -H "Content-Type: application/json" \
         -d '{"message": "When is Rohit working Thursday?"}'

Flutter:
    final resp = await http.post(
        Uri.parse('http://10.0.2.2:7860/api/chat'),
        body: jsonEncode({'message': 'When is Rohit working Thursday?'}),
    );

Python:
    import requests
    r = requests.post("http://localhost:7860/api/chat",
                       json={"message": "When is Rohit working?"})
    print(r.json()["answer"])
"""

import shutil
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag_chat.core import RAGChat, MODELS, PARSERS

# ---------------------------------------------------------------------------
# Request/Response models
# ---------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_api(bot: RAGChat) -> FastAPI:
    """Create FastAPI app backed by a RAGChat instance."""

    api = FastAPI(
        title="RAG Chat API",
        version="0.1.0",
        description="Local document Q&A with hybrid structured + semantic routing.",
    )

    # CORS — allow any origin so Flutter/web apps can call it
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @api.get("/api/health")
    def health():
        return {"status": "ok"}

    @api.get("/api/stats", response_model=StatsResponse)
    def stats():
        return bot.stats()

    @api.post("/api/chat", response_model=ChatResponse)
    def chat(req: ChatRequest):
        if not req.message.strip():
            raise HTTPException(400, "Empty message")
        result = bot.chat(req.message, keep_history=req.keep_history)
        return result

    @api.post("/api/upload", response_model=UploadResponse)
    async def upload(file: UploadFile = File(...)):
        ext = Path(file.filename).suffix.lower()
        if ext not in PARSERS:
            raise HTTPException(400, f"Unsupported type: {ext}. Supported: {list(PARSERS.keys())}")

        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        try:
            result = bot.add_file(tmp_path, file.filename)
            return result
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
