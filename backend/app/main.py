from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.agent.runner import run_agent_stream
from app.db.sqlite_store import ensure_session, get_recent_messages, init_db, save_message
from app.llm.client import stream_rag_answer
from app.rag.chunker import chunk_text, extract_text
from app.rag.store import knowledge_store

init_db()
app = FastAPI(title="AI RAG & Agent Workbench", version="0.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=10)
    min_score: float = Field(default=0.15, ge=0.0, le=1.0)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    session_id: str = Field(default="default", min_length=1)
    mode: Literal["agent", "rag"] = Field(default="agent")
    top_k: int = Field(default=4, ge=1, le=8)
    min_score: float = Field(default=0.15, ge=0.0, le=1.0)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/documents")
async def list_documents() -> dict[str, object]:
    return {"documents": knowledge_store.list_documents()}


@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)) -> dict[str, object]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")

    raw_bytes = await file.read()
    text = extract_text(file.filename, raw_bytes)
    if not text:
        raise HTTPException(status_code=400, detail="未能从文件中提取到文本内容")

    chunks = chunk_text(text=text, doc_name=file.filename)
    count = knowledge_store.upsert_chunks(chunks)
    return {
        "doc_name": file.filename,
        "chunk_count": count,
        "preview": [
            {"chunk_index": c.chunk_index, "section": c.section, "content": c.content[:120]}
            for c in chunks[:3]
        ],
    }


@app.post("/api/rag/search")
async def rag_search(req: SearchRequest) -> dict[str, object]:
    hits = knowledge_store.search(query=req.query, top_k=req.top_k, min_score=req.min_score)
    return {"query": req.query, "hits": hits}


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    ensure_session(req.session_id, req.question)
    history = get_recent_messages(req.session_id, limit=8)
    save_message(req.session_id, "user", req.question)

    async def event_generator() -> AsyncGenerator[str, None]:
        answer_chunks: list[str] = []
        try:
            if req.mode == "agent":
                async for event_name, payload in run_agent_stream(
                    question=req.question, history=history
                ):
                    if event_name == "delta" and isinstance(payload, dict):
                        answer_chunks.append(str(payload.get("content", "")))
                    yield f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
            else:
                sources = knowledge_store.search(
                    query=req.question, top_k=req.top_k, min_score=req.min_score
                )
                yield f"event: sources\ndata: {json.dumps(sources, ensure_ascii=False)}\n\n"
                async for token in stream_rag_answer(
                    question=req.question, sources=sources, history=history
                ):
                    answer_chunks.append(token)
                    yield f"event: delta\ndata: {json.dumps({'content': token}, ensure_ascii=False)}\n\n"
                yield "event: done\ndata: {}\n\n"

            full_answer = "".join(answer_chunks).strip()
            if full_answer:
                save_message(req.session_id, "assistant", full_answer)
        except Exception as exc:
            yield f"event: error\ndata: {json.dumps({'message': str(exc)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
