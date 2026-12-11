"""Yogera — Luganda chatbot API + web UI.

Run:  uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import facts, knowledge, store
from .config import ROOT, SETTINGS, WEB_DIR
from .prompts import (
    FEW_SHOTS,
    build_system_prompt,
    deterministic_current_date_answer,
)
from .providers import ProviderError, get_provider, provider_status

app = FastAPI(title="Yogera — Luganda Chatbot", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

store.init_db()


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: str | None = None
    language: str = "lug"          # lug | en
    tone: str = "auto"             # auto | peer | respect
    teach_mode: bool = False
    english_gloss: bool = False
    temperature: float | None = None


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    backend: str | None = None      # stub | hf | http | local (default: YOGERA_TTS)


class FeedbackRequest(BaseModel):
    message_id: str
    conversation_id: str
    rating: int                   # 1 or -1
    corrected_text: str = ""
    note: str = ""


class SettingsRequest(BaseModel):
    provider: str | None = None
    model: str | None = None
    api_key: str | None = None
    base_url: str | None = None
    temperature: float | None = None


# --------------------------------------------------------------------------- #
# Meta
# --------------------------------------------------------------------------- #
@app.get("/api/health")
async def health():
    return {
        "ok": True,
        "status": provider_status(),
        "stats": {**store.stats(), **knowledge.stats()},
        "learning": {
            "mode": "retrieval+exemplars (no GPU needed)",
            "fine_tune_ready_records": len(store.export_sft_records()),
            "preference_pairs": len(store.export_preference_pairs()),
        },
    }


@app.get("/api/settings")
async def read_settings():
    return provider_status()


@app.get("/api/facts")
async def list_facts():
    return {"items": facts.list_verified_facts()}


@app.get("/api/facts/search")
async def search_facts(q: str):
    matched = facts.answer_for(q)
    return {"matched": matched is not None, "fact": matched}


@app.post("/api/settings")
async def update_settings(payload: SettingsRequest):
    """Runtime override so you can test a key without restarting the server.
    Nothing is written to disk — put permanent keys in .env."""
    if payload.provider:
        SETTINGS.provider = payload.provider.lower()
    if payload.model is not None:
        SETTINGS.model = payload.model.strip()
        if SETTINGS.model:
            os.environ["LLM_MODEL"] = SETTINGS.model
    if payload.base_url is not None:
        SETTINGS.base_url = payload.base_url.strip()
        if SETTINGS.base_url:
            os.environ["LLM_BASE_URL"] = SETTINGS.base_url
    if payload.api_key:
        key = payload.api_key.strip()
        env_name = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "compatible": "LLM_API_KEY",
        }.get(SETTINGS.resolved_provider)
        if env_name:
            os.environ[env_name] = key
    if payload.temperature is not None:
        SETTINGS.temperature = max(0.0, min(1.5, payload.temperature))
    return provider_status()


# --------------------------------------------------------------------------- #
# Chat (SSE)
# --------------------------------------------------------------------------- #
def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/chat")
async def chat(req: ChatRequest, request: Request):
    conv_id = req.conversation_id
    if conv_id:
        if store.get_conversation(conv_id) is None:
            raise HTTPException(404, "conversation not found")
    else:
        conv = store.create_conversation(
            language=req.language, register=req.tone, teach_mode=req.teach_mode
        )
        conv_id = conv["id"]

    user_msg = store.add_message(conv_id, "user", req.message.strip())
    store.touch_conversation(conv_id, title=req.message.strip()[:60])

    context = knowledge.build_context(req.message)
    fact = facts.answer_for(req.message)
    known_answer = deterministic_current_date_answer(req.message) or (fact or {}).get("answer", "")
    system = build_system_prompt(
        language=req.language,
        register=req.tone,
        teach_mode=req.teach_mode,
        english_gloss=req.english_gloss,
        memory=context["prompt_block"],
    )
    history = store.history_for_model(conv_id)  # already ends with this message
    if SETTINGS.use_few_shots:
        history = [*FEW_SHOTS, *history]
    provider = get_provider()
    status = provider_status()

    async def event_stream() -> AsyncIterator[str]:
        yield _sse(
            "meta",
            {
                "conversation_id": conv_id,
                "user_message_id": user_msg["id"],
                "retrieved": {"facts": len(context["documents"]), "exemplars": len(context["exemplars"])},
                **status,
            },
        )
        started = time.perf_counter()
        parts: list[str] = []
        try:
            if known_answer:
                parts.append(known_answer)
                yield _sse("delta", {"text": known_answer})
            else:
                async for piece in provider.stream(
                    history,
                    system=system,
                    temperature=req.temperature if req.temperature is not None else SETTINGS.temperature,
                    max_tokens=SETTINGS.max_tokens,
                ):
                    parts.append(piece)
                    yield _sse("delta", {"text": piece})
                    if await request.is_disconnected():
                        break
        except ProviderError as exc:
            yield _sse("error", {"message": str(exc), "kind": "provider"})
        except Exception as exc:  # network, DNS, timeout...
            yield _sse("error", {"message": f"{type(exc).__name__}: {exc}", "kind": "unknown"})

        text = "".join(parts).strip()
        if not text and not parts:
            text = (
                "Nkusaba ondinde — waaliwo obuzibu mu kutuuka ku kyuma ekitegeera. "
                "Kebera API key yo oba internet, oluvannyuma ogezeeko nate."
            )
        latency = int((time.perf_counter() - started) * 1000)
        saved = store.add_message(
            conv_id,
            "assistant",
            text,
            provider=status["provider"],
            model=status["model"],
            latency_ms=latency,
        )
        yield _sse("done", {"message": saved, "latency_ms": latency})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


@app.post("/api/chat/sync")
async def chat_sync(req: ChatRequest):
    """Non-streaming convenience endpoint (same behaviour, one JSON reply)."""
    if req.conversation_id and store.get_conversation(req.conversation_id) is None:
        raise HTTPException(404, "conversation not found")
    conv_id = req.conversation_id or store.create_conversation(
        language=req.language, register=req.tone, teach_mode=req.teach_mode
    )["id"]
    store.add_message(conv_id, "user", req.message.strip())
    store.touch_conversation(conv_id, title=req.message.strip()[:60])
    provider = get_provider()
    context = knowledge.build_context(req.message)
    fact = facts.answer_for(req.message)
    known_answer = deterministic_current_date_answer(req.message) or (fact or {}).get("answer", "")
    started = time.perf_counter()
    try:
        history = store.history_for_model(conv_id)
        if known_answer:
            text = known_answer
        else:
            if SETTINGS.use_few_shots:
                history = [*FEW_SHOTS, *history]
            text = await provider.complete(
                history,
                system=build_system_prompt(
                    language=req.language,
                    register=req.tone,
                    teach_mode=req.teach_mode,
                    english_gloss=req.english_gloss,
                    memory=context["prompt_block"],
                ),
                temperature=req.temperature if req.temperature is not None else SETTINGS.temperature,
                max_tokens=SETTINGS.max_tokens,
            )
    except (ProviderError, Exception) as exc:  # noqa: BLE001
        raise HTTPException(502, f"provider error: {exc}")
    latency = int((time.perf_counter() - started) * 1000)
    saved = store.add_message(
        conv_id, "assistant", text.strip(), provider=provider.name, model=provider.model, latency_ms=latency
    )
    return {
        "conversation_id": conv_id,
        "reply": saved["content"],
        "message_id": saved["id"],
        "latency_ms": latency,
        "provider": provider.name,
        "model": provider.model,
        "demo_mode": not SETTINGS.is_live,
        "retrieved": {"facts": len(context["documents"]), "exemplars": len(context["exemplars"])},
    }


# --------------------------------------------------------------------------- #
# Conversations & feedback
# --------------------------------------------------------------------------- #
@app.get("/api/conversations")
async def conversations():
    return {"items": store.list_conversations()}


@app.get("/api/conversations/{conv_id}")
async def conversation(conv_id: str):
    conv = store.get_conversation(conv_id)
    if not conv:
        raise HTTPException(404, "conversation not found")
    return conv


@app.delete("/api/conversations/{conv_id}")
async def remove_conversation(conv_id: str):
    return {"deleted": store.delete_conversation(conv_id)}


@app.post("/api/feedback")
async def feedback(req: FeedbackRequest):
    if req.rating not in (1, -1):
        raise HTTPException(400, "rating must be 1 or -1")
    result = store.add_feedback(
        message_id=req.message_id,
        conversation_id=req.conversation_id,
        rating=req.rating,
        corrected_text=req.corrected_text.strip(),
        note=req.note.strip(),
    )

    # Immediate, weight-free learning: a good answer or a human rewrite becomes a
    # preferred-phrasing exemplar that future similar questions retrieve.
    message = store.get_message(req.message_id)
    user_text = store.preceding_user_message(req.message_id)
    learned = None
    if message and user_text:
        if req.corrected_text.strip():
            learned = knowledge.add_exemplar(user_text, req.corrected_text.strip(),
                                             conversation_id=req.conversation_id, origin="correction")
        elif req.rating > 0:
            learned = knowledge.add_exemplar(user_text, message["content"],
                                             conversation_id=req.conversation_id, origin="thumbs_up")
    result["learned"] = learned
    return result


# --------------------------------------------------------------------------- #
# Learning loop -> training data
# --------------------------------------------------------------------------- #
@app.post("/api/export")
async def export(include_unrated: bool = True):
    out_dir = ROOT / "finetune" / "data" / "exported"
    return JSONResponse(store.write_export(out_dir, include_unrated=include_unrated))


@app.get("/api/export/download")
async def export_download():
    out_dir = ROOT / "finetune" / "data" / "exported"
    result = store.write_export(out_dir)
    path = Path(result["sft_path"])
    if not path.exists() or result["sft_records"] == 0:
        raise HTTPException(404, "nothing to export yet — chat a little first")
    return FileResponse(path, filename="yogera_chats_sft.jsonl", media_type="application/jsonl")


# --------------------------------------------------------------------------- #
# Knowledge base + exemplar memory (no GPU required)
# --------------------------------------------------------------------------- #
class KnowledgeRequest(BaseModel):
    title: str = Field(default="", max_length=200)
    text: str = Field(min_length=1, max_length=200_000)
    source: str = "operator"


@app.post("/api/knowledge")
async def add_knowledge(req: KnowledgeRequest):
    return knowledge.add_document(req.title, req.text, req.source)


class BulkKnowledgeRequest(BaseModel):
    documents: list[KnowledgeRequest] = Field(min_length=1, max_length=1000)


@app.post("/api/knowledge/bulk")
async def add_knowledge_bulk(req: BulkKnowledgeRequest):
    """Bulk load for corpus/build_corpus.py --push-to-app (books, newspapers, transcripts)."""
    added = chunks = 0
    for doc in req.documents:
        result = knowledge.add_document(doc.title, doc.text, doc.source)
        added += 1
        chunks += result["chunks"]
    return {"added": added, "chunks_added": chunks, "corpus": knowledge.stats()}


@app.get("/api/knowledge")
async def list_knowledge():
    return {"items": knowledge.list_documents(), "stats": knowledge.stats()}


@app.delete("/api/knowledge/{doc_id}")
async def remove_knowledge(doc_id: str):
    return {"deleted": knowledge.delete_document(doc_id)}


@app.get("/api/knowledge/search")
async def search_knowledge(q: str, k: int = 4):
    return {"query": q, **knowledge.build_context(q, docs=k, exemplars=k)}


# --------------------------------------------------------------------------- #
# Static UI
# --------------------------------------------------------------------------- #
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


# --------------------------------------------------------------------------- #
# Speech (phase two — text has to be right first; see VOICE-PLAN.md)
# --------------------------------------------------------------------------- #
@app.get("/api/tts/status")
async def tts_status():
    from voice.tts import backend_name

    configured = {
        "stub": "always available — silence, not a voice",
        "hf": "needs HF_TOKEN (Sunbird tts-vits-lug)",
        "http": "needs YOGERA_TTS_URL",
        "local": "needs YOGERA_TTS_CMD",
    }
    name = backend_name()
    return {
        "backend": name,
        "real_voice": name != "stub",
        "requirement": configured.get(name, "unknown backend"),
        "backends": configured,
        "note": "Every reply is text-first. Speech is produced from that text, so a bad "
                "sentence sounds exactly as bad as it reads.",
    }


@app.post("/api/tts")
async def tts(req: TTSRequest):
    """Speak a reply. Degrades to silence with an explicit header instead of pretending."""
    from voice.tts import synthesize

    result = synthesize(req.text, backend=req.backend)
    if not result.audio:
        raise HTTPException(status_code=400, detail="; ".join(result.warnings) or "nothing to speak")
    return Response(
        content=result.audio,
        media_type=result.content_type,
        headers={
            "X-TTS-Backend": result.backend,
            "X-TTS-Real-Voice": "true" if result.is_real_voice else "false",
            # HTTP headers are latin-1; Luganda quotes and em dashes must not 500 the request
            "X-TTS-Warnings": "; ".join(result.warnings)[:400].encode("latin-1", "replace").decode("latin-1"),
            "Cache-Control": "no-store",
        },
    )


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")
