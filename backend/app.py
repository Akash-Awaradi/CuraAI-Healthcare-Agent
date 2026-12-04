import json
import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

import ai_agent
import database
from pdf_generator import generate_consultation_pdf

# Load .env from project root or backend folder
ROOT_ENV = Path(__file__).resolve().parent.parent / ".env"
BACKEND_ENV = Path(__file__).resolve().parent / ".env"
if ROOT_ENV.exists():
    load_dotenv(ROOT_ENV)
elif BACKEND_ENV.exists():
    load_dotenv(BACKEND_ENV)

database.init_db()

app = FastAPI(
    title="CuraAI – Intelligent Healthcare Agent API",
    version="1.0.0",
    description="Python FastAPI backend for CuraAI hybrid healthcare AI assistant.",
)

allowed_origins = [
    o.strip()
    for o in os.getenv(
        "CURAAI_ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
    ).split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    conversation_id: Optional[str] = None
    regenerate: bool = False


class CreateConversationRequest(BaseModel):
    title: Optional[str] = Field(default="New Healthcare Consultation", max_length=120)


class SymptomAssessmentRequest(BaseModel):
    age_group: str = Field(..., min_length=1, max_length=60)
    symptoms: str = Field(..., min_length=2, max_length=2000)
    duration: str = Field(..., min_length=1, max_length=120)
    severity: Literal["Mild", "Moderate", "Severe"]
    additional_info: Optional[str] = Field(default="", max_length=2000)


class WellnessRecordRequest(BaseModel):
    record_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    sleep_hours: float = Field(..., ge=0.0, le=24.0)
    hydration_liters: float = Field(..., ge=0.0, le=15.0)
    activity_minutes: int = Field(..., ge=0, le=720)
    mood: Literal["Calm", "Good", "Okay", "Tired", "Stressed", "Low"]
    notes: Optional[str] = Field(default="", max_length=1000)


class SettingsUpdateRequest(BaseModel):
    ai_provider: Optional[Literal["gemini", "ollama", "openai", "groq", "openrouter"]] = None
    model: Optional[str] = Field(default=None, max_length=120)
    api_key: Optional[str] = Field(default=None, max_length=500)
    clear_api_key_for_provider: Optional[Literal["gemini", "openai", "groq", "openrouter"]] = None
    ollama_base_url: Optional[str] = Field(default=None, max_length=250)
    openai_base_url: Optional[str] = Field(default=None, max_length=250)


class ConnectionTestRequest(BaseModel):
    provider: Optional[str] = None
    model: Optional[str] = None
    api_key: Optional[str] = None
    ollama_base_url: Optional[str] = None
    openai_base_url: Optional[str] = None


class FeedbackRequest(BaseModel):
    message_id: str = Field(..., min_length=1)
    conversation_id: str = Field(..., min_length=1)
    rating: Literal["helpful", "not_helpful"]
    comment: Optional[str] = Field(default="", max_length=500)


# ---------------------------------------------------------------------------
# Health & Server Status
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health_check() -> Dict[str, Any]:
    settings = ai_agent.get_public_settings()
    active_p = settings["active_provider"]
    p_info = settings["providers"][active_p]
    return {
        "status": "ok",
        "server": "CuraAI FastAPI Backend",
        "database": "connected",
        "active_provider": active_p,
        "active_model": settings["active_model"],
        "credentials_configured": p_info["has_api_key"],
    }


@app.get("/api/ai/status")
async def ai_status() -> Dict[str, Any]:
    """Performs a live connection check against the active AI provider."""
    return await ai_agent.test_ai_connection()


@app.post("/api/ai/test")
async def ai_test(req: Optional[ConnectionTestRequest] = None) -> Dict[str, Any]:
    override = req.model_dump(exclude_none=True) if req else None
    return await ai_agent.test_ai_connection(override)


# ---------------------------------------------------------------------------
# Chat & Streaming Endpoints
# ---------------------------------------------------------------------------

def _prepare_conversation_for_chat(req: ChatRequest):
    conv_id = req.conversation_id
    if conv_id:
        conv = database.get_conversation(conv_id)
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found.")
    else:
        title_snippet = req.message.strip().split("\n")[0][:60]
        conv = database.create_conversation(title=title_snippet or "Healthcare Consultation")
        conv_id = conv["id"]
        conv["messages"] = []

    history = conv["messages"]
    if req.regenerate:
        if history and history[-1]["role"] == "assistant":
            database.delete_last_assistant_message(conv_id)
            history = history[:-1]
        # Find the last user message to regenerate against
        last_user = next((m for m in reversed(history) if m["role"] == "user"), None)
        if not last_user:
            raise HTTPException(status_code=400, detail="No user message found to regenerate from.")
        prior_history = [m for m in history if m["id"] != last_user["id"]]
        user_msg_record = last_user
        user_text = last_user["content"]
    else:
        prior_history = history
        user_text = req.message.strip()
        user_msg_record = database.add_message(conv_id, "user", user_text)
        if len(history) == 0:
            new_title = user_text.split("\n")[0][:60]
            database.update_conversation_title(conv_id, new_title)

    return conv_id, prior_history, user_msg_record, user_text


@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest) -> Dict[str, Any]:
    conv_id, prior_history, user_msg_record, user_text = _prepare_conversation_for_chat(req)
    try:
        result = await ai_agent.run_chat_turn(user_text, prior_history)
    except ai_agent.AIProviderError as err:
        raise HTTPException(status_code=err.status_code, detail=err.to_dict())

    assistant_msg = database.add_message(
        conv_id, "assistant", result["reply"], metadata=result["metadata"]
    )
    return {
        "conversation_id": conv_id,
        "user_message": user_msg_record,
        "assistant_message": assistant_msg,
    }


@app.post("/api/chat/stream")
async def chat_stream_endpoint(req: ChatRequest):
    conv_id, prior_history, user_msg_record, user_text = _prepare_conversation_for_chat(req)
    plan = ai_agent.prepare_agent_turn(user_text, prior_history)

    async def event_stream():
        # Emit initial metadata event so frontend knows conversation_id & pipeline state
        yield f"data: {json.dumps({'type': 'start', 'conversation_id': conv_id, 'user_message': user_msg_record, 'metadata': plan['metadata']})}\n\n"
        chunks: List[str] = []
        try:
            async for token in ai_agent.stream_llm(
                plan["cfg"],
                plan["system_prompt"],
                plan["llm_messages"],
                plan["safety"],
            ):
                chunks.append(token)
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"

            full_text = "".join(chunks).strip()
            if not full_text:
                raise ai_agent.AIProviderError(
                    code="EMPTY_RESPONSE",
                    message="The AI model returned an empty response.",
                    troubleshooting=["Try sending your question again or check the selected model in Settings."],
                    status_code=502,
                    safety_alert=plan["safety"].emergency_warnings,
                )
            assistant_msg = database.add_message(
                conv_id, "assistant", full_text, metadata=plan["metadata"]
            )
            yield f"data: {json.dumps({'type': 'done', 'conversation_id': conv_id, 'assistant_message': assistant_msg})}\n\n"
        except ai_agent.AIProviderError as err:
            yield f"data: {json.dumps({'type': 'error', **err.to_dict()})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'error': True, 'code': 'INTERNAL_ERROR', 'message': str(exc), 'troubleshooting': ['Check backend logs for details.']})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Conversation History & PDF Export
# ---------------------------------------------------------------------------

@app.get("/api/conversations")
async def list_conversations_endpoint(search: str = Query(default="")) -> Dict[str, Any]:
    return {"conversations": database.list_conversations(search=search)}


@app.post("/api/conversations")
async def create_conversation_endpoint(req: CreateConversationRequest) -> Dict[str, Any]:
    conv = database.create_conversation(title=req.title or "New Healthcare Consultation")
    return {"conversation": conv}


@app.get("/api/conversations/{conversation_id}")
async def get_conversation_endpoint(conversation_id: str) -> Dict[str, Any]:
    conv = database.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"conversation": conv}


@app.delete("/api/conversations/{conversation_id}")
async def delete_conversation_endpoint(conversation_id: str) -> Dict[str, Any]:
    deleted = database.delete_conversation(conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"deleted": True, "conversation_id": conversation_id}


@app.delete("/api/conversations")
async def clear_conversations_endpoint() -> Dict[str, Any]:
    count = database.clear_all_conversations()
    return {"deleted_count": count}


@app.get("/api/conversations/{conversation_id}/pdf")
async def export_conversation_pdf(conversation_id: str):
    conv = database.get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    pdf_bytes = generate_consultation_pdf(conv)
    safe_id = conversation_id[:8]
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="CuraAI_Consultation_{safe_id}.pdf"'
        },
    )


# ---------------------------------------------------------------------------
# Symptom Assessment
# ---------------------------------------------------------------------------

@app.post("/api/symptom-assessment")
async def symptom_assessment_endpoint(req: SymptomAssessmentRequest) -> Dict[str, Any]:
    try:
        assessment = await ai_agent.run_symptom_assessment(
            age_group=req.age_group,
            symptoms=req.symptoms,
            duration=req.duration,
            severity=req.severity,
            additional_info=req.additional_info or "",
        )
    except ai_agent.AIProviderError as err:
        raise HTTPException(status_code=err.status_code, detail=err.to_dict())

    saved = database.save_symptom_assessment(assessment)
    return {"assessment": saved}


@app.get("/api/symptom-assessment")
async def list_symptom_assessments_endpoint() -> Dict[str, Any]:
    return {"assessments": database.list_symptom_assessments()}


# ---------------------------------------------------------------------------
# Wellness Tracker CRUD
# ---------------------------------------------------------------------------

@app.get("/api/wellness")
async def list_wellness_endpoint() -> Dict[str, Any]:
    return {"records": database.list_wellness_records()}


@app.post("/api/wellness")
async def create_wellness_endpoint(req: WellnessRecordRequest) -> Dict[str, Any]:
    record = database.create_wellness_record(req.model_dump())
    return {"record": record}


@app.put("/api/wellness/{record_id}")
async def update_wellness_endpoint(record_id: str, req: WellnessRecordRequest) -> Dict[str, Any]:
    updated = database.update_wellness_record(record_id, req.model_dump())
    if not updated:
        raise HTTPException(status_code=404, detail="Wellness record not found.")
    return {"record": updated}


@app.delete("/api/wellness/{record_id}")
async def delete_wellness_endpoint(record_id: str) -> Dict[str, Any]:
    deleted = database.delete_wellness_record(record_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Wellness record not found.")
    return {"deleted": True, "id": record_id}


# ---------------------------------------------------------------------------
# Healthcare Knowledge Hub & Feedback
# ---------------------------------------------------------------------------

@app.get("/api/knowledge-base")
async def knowledge_base_endpoint(
    q: str = Query(default=""),
    category: str = Query(default=""),
) -> Dict[str, Any]:
    kb = ai_agent.load_knowledge_base()
    articles = kb.get("articles", [])
    if category and category.lower() != "all":
        articles = [a for a in articles if a.get("category", "").lower() == category.lower()]
    if q.strip():
        ql = q.strip().lower()
        articles = [
            a
            for a in articles
            if ql in a.get("title", "").lower()
            or ql in a.get("summary", "").lower()
            or any(ql in kw.lower() for kw in a.get("keywords", []))
        ]
    categories = sorted({a.get("category", "") for a in kb.get("articles", []) if a.get("category")})
    return {
        "articles": articles,
        "categories": categories,
        "glossary": kb.get("medical_glossary", {}),
        "sources_policy": kb.get("sources_policy", ""),
    }


@app.post("/api/feedback")
async def feedback_endpoint(req: FeedbackRequest) -> Dict[str, Any]:
    saved = database.save_feedback(
        message_id=req.message_id,
        conversation_id=req.conversation_id,
        rating=req.rating,
        comment=req.comment or "",
    )
    return {"feedback": saved}


# ---------------------------------------------------------------------------
# Settings & Local Data Deletion
# ---------------------------------------------------------------------------

@app.get("/api/settings")
async def get_settings_endpoint() -> Dict[str, Any]:
    return ai_agent.get_public_settings()


@app.put("/api/settings")
async def update_settings_endpoint(req: SettingsUpdateRequest) -> Dict[str, Any]:
    current = ai_agent.get_runtime_config()
    target_provider = req.ai_provider or current["provider"]

    if req.ai_provider:
        database.set_setting("ai_provider", req.ai_provider)
    if req.model is not None and req.model.strip():
        database.set_setting(f"{target_provider}_model", req.model.strip())
    if req.api_key is not None and req.api_key.strip() and target_provider != "ollama":
        database.set_setting(f"{target_provider}_api_key", req.api_key.strip())
    if req.clear_api_key_for_provider:
        database.delete_setting(f"{req.clear_api_key_for_provider}_api_key")
    if req.ollama_base_url is not None and req.ollama_base_url.strip():
        database.set_setting("ollama_base_url", req.ollama_base_url.strip().rstrip("/"))
    if req.openai_base_url is not None and req.openai_base_url.strip():
        database.set_setting("openai_base_url", req.openai_base_url.strip().rstrip("/"))

    return ai_agent.get_public_settings()


@app.delete("/api/data")
async def delete_local_data_endpoint() -> Dict[str, Any]:
    summary = database.delete_all_personal_data()
    return {"deleted": True, "summary": summary}
