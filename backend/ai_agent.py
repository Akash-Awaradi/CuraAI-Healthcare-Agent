import difflib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

import httpx

import database
from safety_engine import SafetyEvaluation, evaluate_safety

KNOWLEDGE_BASE_PATH = Path(__file__).resolve().parent / "knowledge_base.json"

SYSTEM_PROMPT = """You are CuraAI, an intelligent healthcare information assistant. Your purpose is to provide accurate, understandable and context-aware general healthcare information.

Respond naturally and professionally. Understand the user's question before answering. Maintain conversation context and ask relevant follow-up questions when necessary.

Explain symptoms, general health concepts, preventive healthcare and wellness practices using simple language.

Do not claim to diagnose diseases, prescribe medication, recommend personalized medication dosages or replace qualified medical professionals.

When users report potential emergency warning signs, prioritize immediate professional assistance.

For minors, provide age-appropriate information and encourage support from a trusted adult or healthcare professional when appropriate.

Clearly communicate uncertainty. Never invent medical facts, references or diagnoses. Provide reliable healthcare sources when available.

Do not repeat the same disclaimer unnecessarily. Keep responses helpful, relevant, structured and easy to understand."""

PROVIDER_DEFAULTS = {
    "gemini": {
        "label": "Google Gemini API",
        "default_model": "gemini-2.5-flash",
        "models": ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"],
        "requires_key": True,
    },
    "ollama": {
        "label": "Ollama (Local AI)",
        "default_model": "llama3.2",
        "models": ["llama3.2", "llama3.1", "mistral", "gemma2", "qwen2.5"],
        "requires_key": False,
    },
    "openai": {
        "label": "OpenAI API",
        "default_model": "gpt-4o-mini",
        "models": ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
        "requires_key": True,
    },
    "groq": {
        "label": "Groq API",
        "default_model": "llama-3.3-70b-versatile",
        "models": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
        "requires_key": True,
    },
    "openrouter": {
        "label": "OpenRouter API",
        "default_model": "google/gemini-2.0-flash-001",
        "models": ["google/gemini-2.0-flash-001", "meta-llama/llama-3.3-70b-instruct"],
        "requires_key": True,
    },
}

HEALTH_LEXICON = [
    "headache", "migraine", "fever", "cough", "dehydration", "nausea", "vomiting",
    "diarrhea", "dizziness", "fatigue", "insomnia", "sleep", "breathing", "chest",
    "pain", "sore", "throat", "influenza", "cold", "allergy", "hypertension",
    "diabetes", "stomach", "abdominal", "hydration", "electrolytes", "infection",
    "anxiety", "stress", "medicine", "prescription", "medication", "symptom",
    "symptoms", "temperature", "chills", "weakness", "swelling", "rash",
]


class AIProviderError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        troubleshooting: Optional[List[str]] = None,
        status_code: int = 503,
        safety_alert: Optional[List[str]] = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.troubleshooting = troubleshooting or []
        self.status_code = status_code
        self.safety_alert = safety_alert or []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error": True,
            "code": self.code,
            "message": self.message,
            "troubleshooting": self.troubleshooting,
            "safety_alert": self.safety_alert,
        }


def load_knowledge_base() -> Dict[str, Any]:
    with open(KNOWLEDGE_BASE_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def mask_api_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "•" * len(key)
    return f"{key[:4]}{'•' * max(4, len(key) - 8)}{key[-4:]}"


def get_runtime_config() -> Dict[str, Any]:
    db_settings = database.get_all_settings()

    provider = (db_settings.get("ai_provider") or os.getenv("AI_PROVIDER", "gemini")).strip().lower()
    if provider not in PROVIDER_DEFAULTS:
        provider = "gemini"

    gemini_key = db_settings.get("gemini_api_key") or os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = db_settings.get("openai_api_key") or os.getenv("OPENAI_API_KEY", "").strip()
    groq_key = db_settings.get("groq_api_key") or os.getenv("GROQ_API_KEY", "").strip()
    openrouter_key = db_settings.get("openrouter_api_key") or os.getenv("OPENROUTER_API_KEY", "").strip()

    ollama_base_url = (
        db_settings.get("ollama_base_url")
        or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    ).strip().rstrip("/")
    openai_base_url = (
        db_settings.get("openai_base_url")
        or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    ).strip().rstrip("/")

    model_map = {
        "gemini": db_settings.get("gemini_model") or os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        "ollama": db_settings.get("ollama_model") or os.getenv("OLLAMA_MODEL", "llama3.2"),
        "openai": db_settings.get("openai_model") or os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "groq": db_settings.get("groq_model") or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        "openrouter": db_settings.get("openrouter_model") or os.getenv("OPENROUTER_MODEL", "google/gemini-2.0-flash-001"),
    }

    key_map = {
        "gemini": gemini_key,
        "ollama": "",
        "openai": openai_key,
        "groq": groq_key,
        "openrouter": openrouter_key,
    }

    timeout_seconds = float(os.getenv("AI_REQUEST_TIMEOUT_SECONDS", "45"))
    max_history = int(os.getenv("AI_MAX_HISTORY_MESSAGES", "16"))
    temperature = float(os.getenv("AI_TEMPERATURE", "0.4"))

    return {
        "provider": provider,
        "model": model_map[provider],
        "api_key": key_map[provider],
        "models": model_map,
        "keys": key_map,
        "ollama_base_url": ollama_base_url,
        "openai_base_url": openai_base_url,
        "timeout_seconds": timeout_seconds,
        "max_history": max_history,
        "temperature": temperature,
    }


def get_public_settings() -> Dict[str, Any]:
    cfg = get_runtime_config()
    provider = cfg["provider"]
    keys = cfg["keys"]
    provider_status = {}
    for p_name, meta in PROVIDER_DEFAULTS.items():
        has_key = bool(keys.get(p_name)) if meta["requires_key"] else True
        provider_status[p_name] = {
            "label": meta["label"],
            "requires_key": meta["requires_key"],
            "has_api_key": has_key,
            "api_key_masked": mask_api_key(keys.get(p_name, "")) if meta["requires_key"] else "",
            "model": cfg["models"][p_name],
            "suggested_models": meta["models"],
        }
    return {
        "active_provider": provider,
        "active_model": cfg["model"],
        "ollama_base_url": cfg["ollama_base_url"],
        "openai_base_url": cfg["openai_base_url"],
        "providers": provider_status,
    }


# ---------------------------------------------------------------------------
# 1. Perception & 2. NLU Modules
# ---------------------------------------------------------------------------

@dataclass
class PerceptionResult:
    raw_text: str
    normalized_text: str
    spelling_corrections: Dict[str, str] = field(default_factory=dict)
    tokens: List[str] = field(default_factory=list)


@dataclass
class NLUResult:
    intent: str
    detected_symptoms: List[str]
    duration_mentions: List[str]
    is_follow_up: bool
    is_medical_query: bool
    glossary_matches: List[Dict[str, str]]


def perceive_input(user_text: str) -> PerceptionResult:
    raw = user_text.strip()
    cleaned = re.sub(r"\s+", " ", raw)
    words = re.findall(r"[A-Za-z0-9'-]+", cleaned.lower())
    corrections: Dict[str, str] = {}
    normalized_words: List[str] = []

    for w in words:
        if len(w) >= 4 and w not in HEALTH_LEXICON:
            matches = difflib.get_close_matches(w, HEALTH_LEXICON, n=1, cutoff=0.80)
            if matches and matches[0] != w:
                corrections[w] = matches[0]
                normalized_words.append(matches[0])
                continue
        normalized_words.append(w)

    normalized_text = cleaned
    for typo, fixed in corrections.items():
        normalized_text = re.sub(rf"\b{re.escape(typo)}\b", fixed, normalized_text, flags=re.IGNORECASE)

    return PerceptionResult(
        raw_text=raw,
        normalized_text=normalized_text,
        spelling_corrections=corrections,
        tokens=normalized_words,
    )


def understand_nlu(
    perception: PerceptionResult,
    history_messages: List[Dict[str, Any]],
    kb: Dict[str, Any],
) -> NLUResult:
    lower = perception.normalized_text.lower()
    symptom_vocab = {
        "headache", "migraine", "fever", "cough", "dehydration", "nausea",
        "vomiting", "diarrhea", "dizziness", "fatigue", "insomnia", "chest pain",
        "difficulty breathing", "shortness of breath", "sore throat", "chills",
        "stomach pain", "rash", "swelling", "weakness", "body aches",
    }
    detected_symptoms = [s for s in symptom_vocab if s in lower]

    duration_matches = re.findall(
        r"\b(yesterday|today|this morning|last night|\d+\s*(?:hour|hours|day|days|week|weeks|month|months))\b",
        lower,
    )

    follow_up_cues = [
        "it started", "it began", "since yesterday", "also", "what about",
        "should i", "is that", "how long", "they", "it feels", "getting worse",
    ]
    is_follow_up = len(history_messages) > 0 and (
        any(cue in lower for cue in follow_up_cues)
        or (len(perception.tokens) <= 8 and len(duration_matches) > 0)
    )

    glossary = kb.get("medical_glossary", {})
    glossary_matches = [
        {"term": term, "definition": definition}
        for term, definition in glossary.items()
        if term.lower() in lower
    ]

    # Classify primary intent
    if any(k in lower for k in ["prescribe", "prescription", "dosage", "diagnose me"]):
        intent = "boundary_clinical_request"
    elif any(k in lower for k in ["what is ", "difference between", "explain ", "meaning of"]) and not detected_symptoms:
        intent = "health_education_or_terminology"
    elif detected_symptoms or is_follow_up:
        intent = "symptom_guidance"
    elif any(k in lower for k in ["sleep", "diet", "nutrition", "exercise", "water", "stress", "hygiene", "prevent"]):
        intent = "wellness_education"
    else:
        intent = "general_or_offtopic"

    health_markers = set(HEALTH_LEXICON) | {
        "health", "medical", "doctor", "nurse", "clinic", "hospital", "flu",
        "wellness", "mental", "nutrition", "diet", "water", "hydration", "exercise",
    }
    is_medical_query = bool(
        detected_symptoms
        or glossary_matches
        or any(tok in health_markers for tok in perception.tokens)
        or is_follow_up
    )

    return NLUResult(
        intent=intent,
        detected_symptoms=sorted(detected_symptoms),
        duration_mentions=duration_matches,
        is_follow_up=is_follow_up,
        is_medical_query=is_medical_query,
        glossary_matches=glossary_matches,
    )


# ---------------------------------------------------------------------------
# 3. Context Manager & 4. Knowledge Base Retriever
# ---------------------------------------------------------------------------

def build_context_summary(history_messages: List[Dict[str, Any]], max_turns: int) -> Tuple[List[Dict[str, str]], str]:
    recent = history_messages[-max_turns:] if history_messages else []
    formatted = [
        {"role": m["role"], "content": m["content"]}
        for m in recent
        if m.get("role") in ("user", "assistant")
    ]
    user_turns = [m["content"] for m in formatted if m["role"] == "user"]
    summary = " | ".join(t[:180] for t in user_turns[-4:]) if user_turns else "No prior user turns."
    return formatted, summary


def retrieve_kb_context(text: str, context_summary: str, kb: Dict[str, Any], top_k: int = 2) -> List[Dict[str, Any]]:
    query = f"{text} {context_summary}".lower()
    scored: List[Tuple[int, Dict[str, Any]]] = []
    for article in kb.get("articles", []):
        score = 0
        for kw in article.get("keywords", []):
            if kw.lower() in query:
                score += 2
        if article.get("category", "").lower() in query:
            score += 1
        if score > 0:
            scored.append((score, article))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [item[1] for item in scored[:top_k]]


# ---------------------------------------------------------------------------
# 5-7. Decision Engine & Real LLM Provider Calls
# ---------------------------------------------------------------------------

def _build_augmented_system_prompt(
    perception: PerceptionResult,
    nlu: NLUResult,
    safety: SafetyEvaluation,
    kb_articles: List[Dict[str, Any]],
    context_summary: str,
) -> str:
    sections = [SYSTEM_PROMPT]

    sections.append(
        "\n--- AGENT PIPELINE CONTEXT (Internal Grounding) ---\n"
        f"- Detected Intent: {nlu.intent}\n"
        f"- Active Conversation Context: {context_summary}\n"
        f"- Risk Level: {safety.risk_level}"
    )

    if perception.spelling_corrections:
        corr_str = ", ".join(f"'{k}' -> '{v}'" for k, v in perception.spelling_corrections.items())
        sections.append(
            f"- Spelling/Informal Normalization Hints: {corr_str}. Understand the user's intended meaning naturally without mocking typos."
        )

    if nlu.detected_symptoms:
        sections.append(f"- Mentioned Symptoms: {', '.join(nlu.detected_symptoms)}")

    if nlu.glossary_matches:
        gloss_str = "; ".join(f"{g['term']}: {g['definition']}" for g in nlu.glossary_matches)
        sections.append(f"- Plain-Language Glossary Reference: {gloss_str}")

    if safety.safety_directives:
        sections.append("- Mandatory Safety Directives:\n  * " + "\n  * ".join(safety.safety_directives))

    if kb_articles:
        kb_lines = []
        for art in kb_articles:
            srcs = ", ".join(f"{s['organization']} ({s['url']})" for s in art.get("sources", []))
            pts = " ".join(art.get("key_points", [])[:3])
            kb_lines.append(f"  * [{art['title']}] {pts} Warning signs: {art.get('when_to_seek_care', '')} Sources: {srcs}")
        sections.append("- Verified WHO/NHS/CDC Knowledge Base Context (cite only these verified URLs when helpful):\n" + "\n".join(kb_lines))

    if nlu.intent == "general_or_offtopic" and not nlu.is_medical_query:
        sections.append(
            "- Non-Medical / Off-Topic Handling: Politely let the user know you specialize in healthcare and wellness education, and invite them to share any health, symptom, or wellness questions."
        )

    sections.append(
        "- Formatting: Use clear Markdown headings/bullet points where helpful. Keep the response concise, empathetic, structured, and easy to scan."
    )
    return "\n".join(sections)


def _validate_provider_ready(cfg: Dict[str, Any], safety: Optional[SafetyEvaluation] = None) -> None:
    provider = cfg["provider"]
    meta = PROVIDER_DEFAULTS[provider]
    alerts = safety.emergency_warnings if safety else []
    if meta["requires_key"] and not cfg["api_key"]:
        raise AIProviderError(
            code="MISSING_API_KEY",
            message=f"No API key is configured for {meta['label']}.",
            troubleshooting=[
                f"Open the Settings page in CuraAI and enter your {meta['label']} key.",
                "Alternatively, add your key to the .env file in the project root and restart the backend.",
                "Or switch the AI provider in Settings to Ollama if you have a local model running.",
            ],
            status_code=400,
            safety_alert=alerts,
        )


def _map_http_error(
    provider: str,
    status_code: int,
    detail: str,
    safety: Optional[SafetyEvaluation] = None,
) -> AIProviderError:
    label = PROVIDER_DEFAULTS[provider]["label"]
    alerts = safety.emergency_warnings if safety else []

    if status_code in (401, 403):
        return AIProviderError(
            code="INVALID_API_KEY",
            message=f"{label} rejected the configured API key (HTTP {status_code}).",
            troubleshooting=[
                f"Verify that your {label} API key is copied completely without extra spaces.",
                "Check in your provider console that the key has not expired or been revoked.",
                "Update the key in Settings and click 'Test AI Connection'.",
            ],
            status_code=401,
            safety_alert=alerts,
        )
    if status_code == 404:
        return AIProviderError(
            code="MODEL_NOT_FOUND",
            message=f"The configured model was not found on {label} (HTTP 404). {detail[:200]}",
            troubleshooting=[
                "Check the model name in Settings (e.g., gemini-2.5-flash for Gemini, or llama3.2 for Ollama).",
                "For Ollama, run 'ollama pull <model>' first to download the model locally.",
            ],
            status_code=404,
            safety_alert=alerts,
        )
    if status_code == 429:
        return AIProviderError(
            code="RATE_LIMIT_EXCEEDED",
            message=f"{label} rate limit or quota was exceeded (HTTP 429). Please wait briefly and try again.",
            troubleshooting=[
                "Wait 30-60 seconds before sending another request.",
                "Check your API quota/billing tier in the provider dashboard.",
            ],
            status_code=429,
            safety_alert=alerts,
        )
    return AIProviderError(
        code="PROVIDER_HTTP_ERROR",
        message=f"{label} returned an unexpected error (HTTP {status_code}): {detail[:240]}",
        troubleshooting=[
            "Check the Settings page and run 'Test AI Connection'.",
            "Verify the selected model name and API endpoint are valid.",
        ],
        status_code=502,
        safety_alert=alerts,
    )


async def _call_gemini(
    cfg: Dict[str, Any],
    system_prompt: str,
    messages: List[Dict[str, str]],
    safety: Optional[SafetyEvaluation] = None,
) -> str:
    model = cfg["model"]
    api_key = cfg["api_key"]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    contents = [
        {
            "role": "model" if m["role"] == "assistant" else "user",
            "parts": [{"text": m["content"]}],
        }
        for m in messages
    ]

    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {
            "temperature": cfg["temperature"],
            "maxOutputTokens": 1200,
        },
    }

    alerts = safety.emergency_warnings if safety else []
    try:
        async with httpx.AsyncClient(timeout=cfg["timeout_seconds"]) as client:
            resp = await client.post(url, params={"key": api_key}, json=payload)
    except httpx.TimeoutException:
        raise AIProviderError(
            code="PROVIDER_TIMEOUT",
            message=f"Google Gemini timed out after {int(cfg['timeout_seconds'])} seconds.",
            troubleshooting=[
                "Check your internet connection stability.",
                "Try again or increase AI_REQUEST_TIMEOUT_SECONDS in .env.",
            ],
            status_code=504,
            safety_alert=alerts,
        )
    except httpx.RequestError as exc:
        raise AIProviderError(
            code="NETWORK_UNREACHABLE",
            message=f"Could not reach Google Gemini API: {exc.__class__.__name__}.",
            troubleshooting=[
                "Check that your machine has an active internet connection.",
                "Ensure firewalls or proxies are not blocking generativelanguage.googleapis.com.",
                "Alternatively, switch to Ollama in Settings for offline local inference.",
            ],
            status_code=503,
            safety_alert=alerts,
        )

    if resp.status_code >= 400:
        raise _map_http_error("gemini", resp.status_code, resp.text, safety)

    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise AIProviderError(
            code="EMPTY_RESPONSE",
            message="Gemini returned no response candidates (possibly filtered by safety settings).",
            troubleshooting=["Try rephrasing your question clearly."],
            status_code=502,
            safety_alert=alerts,
        )
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise AIProviderError(
            code="EMPTY_RESPONSE",
            message="Gemini returned an empty response.",
            troubleshooting=["Retry your message or check the selected Gemini model."],
            status_code=502,
            safety_alert=alerts,
        )
    return text


async def _stream_gemini(
    cfg: Dict[str, Any],
    system_prompt: str,
    messages: List[Dict[str, str]],
    safety: Optional[SafetyEvaluation] = None,
) -> AsyncGenerator[str, None]:
    model = cfg["model"]
    api_key = cfg["api_key"]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent"
    contents = [
        {
            "role": "model" if m["role"] == "assistant" else "user",
            "parts": [{"text": m["content"]}],
        }
        for m in messages
    ]
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {
            "temperature": cfg["temperature"],
            "maxOutputTokens": 1200,
        },
    }
    alerts = safety.emergency_warnings if safety else []
    try:
        async with httpx.AsyncClient(timeout=cfg["timeout_seconds"]) as client:
            async with client.stream("POST", url, params={"key": api_key, "alt": "sse"}, json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise _map_http_error("gemini", resp.status_code, body, safety)
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw_json = line[5:].strip()
                    if not raw_json or raw_json == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(raw_json)
                    except json.JSONDecodeError:
                        continue
                    for cand in chunk.get("candidates", []):
                        for part in cand.get("content", {}).get("parts", []):
                            txt = part.get("text", "")
                            if txt:
                                yield txt
    except AIProviderError:
        raise
    except httpx.TimeoutException:
        raise AIProviderError(
            code="PROVIDER_TIMEOUT",
            message=f"Google Gemini stream timed out after {int(cfg['timeout_seconds'])} seconds.",
            troubleshooting=["Check your internet connection and try again."],
            status_code=504,
            safety_alert=alerts,
        )
    except httpx.RequestError as exc:
        raise AIProviderError(
            code="NETWORK_UNREACHABLE",
            message=f"Could not connect to Google Gemini API: {exc.__class__.__name__}.",
            troubleshooting=[
                "Verify your internet connection.",
                "Or switch to Ollama in Settings for local AI inference.",
            ],
            status_code=503,
            safety_alert=alerts,
        )


async def _call_ollama(
    cfg: Dict[str, Any],
    system_prompt: str,
    messages: List[Dict[str, str]],
    safety: Optional[SafetyEvaluation] = None,
) -> str:
    url = f"{cfg['ollama_base_url']}/api/chat"
    payload = {
        "model": cfg["model"],
        "stream": False,
        "options": {"temperature": cfg["temperature"]},
        "messages": [{"role": "system", "content": system_prompt}, *messages],
    }
    alerts = safety.emergency_warnings if safety else []
    try:
        async with httpx.AsyncClient(timeout=cfg["timeout_seconds"]) as client:
            resp = await client.post(url, json=payload)
    except httpx.TimeoutException:
        raise AIProviderError(
            code="PROVIDER_TIMEOUT",
            message=f"Ollama timed out after {int(cfg['timeout_seconds'])} seconds.",
            troubleshooting=["Local model inference may be taking longer; try a smaller model like llama3.2."],
            status_code=504,
            safety_alert=alerts,
        )
    except httpx.RequestError:
        raise AIProviderError(
            code="OLLAMA_UNREACHABLE",
            message=f"Could not connect to Ollama at {cfg['ollama_base_url']}.",
            troubleshooting=[
                "Ensure Ollama is installed and running (run 'ollama serve' in a terminal).",
                f"Verify the Ollama base URL ({cfg['ollama_base_url']}) in Settings.",
                f"Ensure the model is pulled locally: 'ollama pull {cfg['model']}'.",
            ],
            status_code=503,
            safety_alert=alerts,
        )

    if resp.status_code >= 400:
        raise _map_http_error("ollama", resp.status_code, resp.text, safety)

    data = resp.json()
    text = (data.get("message") or {}).get("content", "").strip()
    if not text:
        raise AIProviderError(
            code="EMPTY_RESPONSE",
            message="Ollama returned an empty response.",
            troubleshooting=[f"Verify that model '{cfg['model']}' is installed with 'ollama list'."],
            status_code=502,
            safety_alert=alerts,
        )
    return text


async def _stream_ollama(
    cfg: Dict[str, Any],
    system_prompt: str,
    messages: List[Dict[str, str]],
    safety: Optional[SafetyEvaluation] = None,
) -> AsyncGenerator[str, None]:
    url = f"{cfg['ollama_base_url']}/api/chat"
    payload = {
        "model": cfg["model"],
        "stream": True,
        "options": {"temperature": cfg["temperature"]},
        "messages": [{"role": "system", "content": system_prompt}, *messages],
    }
    alerts = safety.emergency_warnings if safety else []
    try:
        async with httpx.AsyncClient(timeout=cfg["timeout_seconds"]) as client:
            async with client.stream("POST", url, json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise _map_http_error("ollama", resp.status_code, body, safety)
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    txt = (chunk.get("message") or {}).get("content", "")
                    if txt:
                        yield txt
    except AIProviderError:
        raise
    except httpx.TimeoutException:
        raise AIProviderError(
            code="PROVIDER_TIMEOUT",
            message=f"Ollama stream timed out after {int(cfg['timeout_seconds'])} seconds.",
            troubleshooting=["Try a smaller local model or increase timeout."],
            status_code=504,
            safety_alert=alerts,
        )
    except httpx.RequestError:
        raise AIProviderError(
            code="OLLAMA_UNREACHABLE",
            message=f"Could not connect to Ollama at {cfg['ollama_base_url']}.",
            troubleshooting=[
                "Start Ollama with 'ollama serve' and verify the URL in Settings.",
                f"Pull the model if needed: 'ollama pull {cfg['model']}'.",
            ],
            status_code=503,
            safety_alert=alerts,
        )


def _openai_endpoint(cfg: Dict[str, Any]) -> str:
    provider = cfg["provider"]
    if provider == "groq":
        return "https://api.groq.com/openai/v1/chat/completions"
    if provider == "openrouter":
        return "https://openrouter.ai/api/v1/chat/completions"
    return f"{cfg['openai_base_url']}/chat/completions"


async def _call_openai_compat(
    cfg: Dict[str, Any],
    system_prompt: str,
    messages: List[Dict[str, str]],
    safety: Optional[SafetyEvaluation] = None,
) -> str:
    url = _openai_endpoint(cfg)
    headers = {
        "Authorization": f"Bearer {cfg['api_key']}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": cfg["model"],
        "temperature": cfg["temperature"],
        "messages": [{"role": "system", "content": system_prompt}, *messages],
    }
    alerts = safety.emergency_warnings if safety else []
    try:
        async with httpx.AsyncClient(timeout=cfg["timeout_seconds"]) as client:
            resp = await client.post(url, headers=headers, json=payload)
    except httpx.TimeoutException:
        raise AIProviderError(
            code="PROVIDER_TIMEOUT",
            message=f"{PROVIDER_DEFAULTS[cfg['provider']]['label']} timed out.",
            troubleshooting=["Check your internet connection and retry."],
            status_code=504,
            safety_alert=alerts,
        )
    except httpx.RequestError as exc:
        raise AIProviderError(
            code="NETWORK_UNREACHABLE",
            message=f"Could not reach {PROVIDER_DEFAULTS[cfg['provider']]['label']}: {exc.__class__.__name__}.",
            troubleshooting=["Verify internet access and endpoint configuration in Settings."],
            status_code=503,
            safety_alert=alerts,
        )

    if resp.status_code >= 400:
        raise _map_http_error(cfg["provider"], resp.status_code, resp.text, safety)

    data = resp.json()
    choices = data.get("choices") or []
    text = (choices[0].get("message") or {}).get("content", "").strip() if choices else ""
    if not text:
        raise AIProviderError(
            code="EMPTY_RESPONSE",
            message="Provider returned an empty response.",
            troubleshooting=["Check model availability in Settings."],
            status_code=502,
            safety_alert=alerts,
        )
    return text


async def _stream_openai_compat(
    cfg: Dict[str, Any],
    system_prompt: str,
    messages: List[Dict[str, str]],
    safety: Optional[SafetyEvaluation] = None,
) -> AsyncGenerator[str, None]:
    url = _openai_endpoint(cfg)
    headers = {
        "Authorization": f"Bearer {cfg['api_key']}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": cfg["model"],
        "temperature": cfg["temperature"],
        "stream": True,
        "messages": [{"role": "system", "content": system_prompt}, *messages],
    }
    alerts = safety.emergency_warnings if safety else []
    try:
        async with httpx.AsyncClient(timeout=cfg["timeout_seconds"]) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise _map_http_error(cfg["provider"], resp.status_code, body, safety)
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if choices:
                        delta = (choices[0].get("delta") or {}).get("content", "")
                        if delta:
                            yield delta
    except AIProviderError:
        raise
    except httpx.TimeoutException:
        raise AIProviderError(
            code="PROVIDER_TIMEOUT",
            message=f"{PROVIDER_DEFAULTS[cfg['provider']]['label']} timed out during streaming.",
            troubleshooting=["Retry your message or verify network stability."],
            status_code=504,
            safety_alert=alerts,
        )
    except httpx.RequestError as exc:
        raise AIProviderError(
            code="NETWORK_UNREACHABLE",
            message=f"Could not connect to {PROVIDER_DEFAULTS[cfg['provider']]['label']}: {exc.__class__.__name__}.",
            troubleshooting=["Check internet connection and firewall settings."],
            status_code=503,
            safety_alert=alerts,
        )


async def invoke_llm(
    cfg: Dict[str, Any],
    system_prompt: str,
    messages: List[Dict[str, str]],
    safety: Optional[SafetyEvaluation] = None,
) -> str:
    _validate_provider_ready(cfg, safety)
    provider = cfg["provider"]
    if provider == "gemini":
        return await _call_gemini(cfg, system_prompt, messages, safety)
    if provider == "ollama":
        return await _call_ollama(cfg, system_prompt, messages, safety)
    return await _call_openai_compat(cfg, system_prompt, messages, safety)


async def stream_llm(
    cfg: Dict[str, Any],
    system_prompt: str,
    messages: List[Dict[str, str]],
    safety: Optional[SafetyEvaluation] = None,
) -> AsyncGenerator[str, None]:
    _validate_provider_ready(cfg, safety)
    provider = cfg["provider"]
    if provider == "gemini":
        async for chunk in _stream_gemini(cfg, system_prompt, messages, safety):
            yield chunk
    elif provider == "ollama":
        async for chunk in _stream_ollama(cfg, system_prompt, messages, safety):
            yield chunk
    else:
        async for chunk in _stream_openai_compat(cfg, system_prompt, messages, safety):
            yield chunk


# ---------------------------------------------------------------------------
# Public Agent Entrypoints
# ---------------------------------------------------------------------------

def prepare_agent_turn(
    user_message: str,
    history_messages: List[Dict[str, Any]],
) -> Dict[str, Any]:
    cfg = get_runtime_config()
    kb = load_knowledge_base()

    perception = perceive_input(user_message)
    nlu = understand_nlu(perception, history_messages, kb)
    llm_history, context_summary = build_context_summary(history_messages, cfg["max_history"])
    kb_articles = retrieve_kb_context(perception.normalized_text, context_summary, kb)
    safety = evaluate_safety(perception.normalized_text, context_text=context_summary)

    augmented_prompt = _build_augmented_system_prompt(
        perception, nlu, safety, kb_articles, context_summary
    )
    llm_messages = [*llm_history, {"role": "user", "content": user_message}]

    sources = []
    for art in kb_articles:
        for src in art.get("sources", []):
            sources.append(src)

    metadata = {
        "provider": cfg["provider"],
        "model": cfg["model"],
        "pipeline": {
            "perception_corrections": perception.spelling_corrections,
            "nlu_intent": nlu.intent,
            "detected_symptoms": nlu.detected_symptoms,
            "is_follow_up": nlu.is_follow_up,
            "risk_level": safety.risk_level,
            "safety_reasoning": safety.reasoning_summary,
            "kb_articles_used": [a["title"] for a in kb_articles],
        },
        "sources": sources,
    }
    return {
        "cfg": cfg,
        "safety": safety,
        "system_prompt": augmented_prompt,
        "llm_messages": llm_messages,
        "metadata": metadata,
    }


async def run_chat_turn(
    user_message: str,
    history_messages: List[Dict[str, Any]],
) -> Dict[str, Any]:
    plan = prepare_agent_turn(user_message, history_messages)
    reply_text = await invoke_llm(
        plan["cfg"],
        plan["system_prompt"],
        plan["llm_messages"],
        plan["safety"],
    )
    return {
        "reply": reply_text,
        "metadata": plan["metadata"],
    }


async def test_ai_connection(override_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = get_runtime_config()
    if override_cfg:
        if override_cfg.get("provider"):
            cfg["provider"] = override_cfg["provider"].strip().lower()
        if override_cfg.get("model"):
            cfg["model"] = override_cfg["model"].strip()
        if override_cfg.get("api_key"):
            cfg["api_key"] = override_cfg["api_key"].strip()
        if override_cfg.get("ollama_base_url"):
            cfg["ollama_base_url"] = override_cfg["ollama_base_url"].strip().rstrip("/")
        if override_cfg.get("openai_base_url"):
            cfg["openai_base_url"] = override_cfg["openai_base_url"].strip().rstrip("/")

    provider = cfg["provider"]
    if provider not in PROVIDER_DEFAULTS:
        return {
            "connected": False,
            "provider": provider,
            "model": cfg["model"],
            "latency_ms": None,
            "error_code": "UNKNOWN_PROVIDER",
            "message": f"Unsupported AI provider '{provider}'.",
            "troubleshooting": ["Choose one of: gemini, ollama, openai, groq, openrouter."],
        }

    start = time.perf_counter()
    try:
        reply = await invoke_llm(
            cfg,
            "You are CuraAI connection diagnostics. Reply with exactly: OK",
            [{"role": "user", "content": "Connection test. Reply with OK."}],
            safety=None,
        )
        latency = round((time.perf_counter() - start) * 1000, 1)
        return {
            "connected": True,
            "provider": provider,
            "provider_label": PROVIDER_DEFAULTS[provider]["label"],
            "model": cfg["model"],
            "latency_ms": latency,
            "message": f"Connected to {PROVIDER_DEFAULTS[provider]['label']} ({cfg['model']}) in {latency} ms.",
            "sample_reply": reply[:60],
            "troubleshooting": [],
        }
    except AIProviderError as err:
        return {
            "connected": False,
            "provider": provider,
            "provider_label": PROVIDER_DEFAULTS[provider]["label"],
            "model": cfg["model"],
            "latency_ms": None,
            "error_code": err.code,
            "message": err.message,
            "troubleshooting": err.troubleshooting,
        }


async def run_symptom_assessment(
    age_group: str,
    symptoms: str,
    duration: str,
    severity: str,
    additional_info: str = "",
) -> Dict[str, Any]:
    cfg = get_runtime_config()
    kb = load_knowledge_base()
    combined_input = f"Age group: {age_group}. Symptoms: {symptoms}. Duration: {duration}. Severity: {severity}. Notes: {additional_info}"
    perception = perceive_input(symptoms)
    nlu = understand_nlu(perception, [], kb)
    kb_articles = retrieve_kb_context(combined_input, "", kb)
    safety = evaluate_safety(combined_input, age_group=age_group, severity=severity)

    kb_context = "\n".join(
        f"- {a['title']}: {' '.join(a['key_points'][:2])} Warning signs: {a['when_to_seek_care']}"
        for a in kb_articles
    ) or "General evidence-based preventive and triage guidance."

    assessment_prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        "You are performing a structured Intelligent Symptom Assessment (educational only, NOT a diagnosis).\n"
        f"Safety Engine Evaluation: {safety.reasoning_summary}\n"
        f"Safety Directives: {'; '.join(safety.safety_directives) or 'Standard educational caution.'}\n"
        f"Knowledge Base Context:\n{kb_context}\n\n"
        "Respond ONLY with a valid JSON object matching this exact schema (no markdown fences):\n"
        "{\n"
        '  "summary_text": "Concise summary of the user-reported symptoms and context.",\n'
        '  "educational_guidance": "Clear, empathetic Markdown-formatted general healthcare education about what these symptoms can commonly involve and safe supportive self-care. Never state a definitive diagnosis or probability score.",\n'
        '  "warning_signs": ["Warning sign 1 requiring urgent care", "Warning sign 2"],\n'
        '  "recommended_care": "Clear recommendation on appropriate professional care level (e.g., emergency care, primary care visit, pharmacist, or monitoring).",\n'
        '  "reasoning_explanation": "Transparent explanation of how the CuraAI agent reasoned from age group, duration, severity, knowledge base, and safety checks.",\n'
        '  "follow_up_questions": ["Relevant clarifying question 1", "Relevant clarifying question 2", "Relevant clarifying question 3"]\n'
        "}"
    )

    user_payload = (
        f"Age Group: {age_group}\n"
        f"Reported Symptoms: {symptoms}\n"
        f"Duration: {duration}\n"
        f"Severity: {severity}\n"
        f"Additional Information: {additional_info or 'None provided'}"
    )

    raw_reply = await invoke_llm(
        cfg,
        assessment_prompt,
        [{"role": "user", "content": user_payload}],
        safety=safety,
    )

    # Parse JSON cleanly even if model wraps in ```json ... ```
    cleaned = raw_reply.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        parsed = {
            "summary_text": f"Reported {symptoms} ({severity} severity) for {duration} in age group: {age_group}.",
            "educational_guidance": raw_reply,
            "warning_signs": safety.emergency_warnings or [
                "Difficulty breathing, chest pain, sudden confusion, severe worsening, or inability to keep fluids down."
            ],
            "recommended_care": "Consult a qualified healthcare professional if symptoms persist, worsen, or cause concern.",
            "reasoning_explanation": (
                f"NLU detected intent '{nlu.intent}' with safety risk level '{safety.risk_level}'. "
                f"{safety.reasoning_summary}"
            ),
            "follow_up_questions": [
                "Are you experiencing any fever, dizziness, or new symptoms?",
                "Do symptoms change with rest, hydration, or time of day?",
            ],
        }

    # Ensure safety warnings are never omitted when emergency flags exist
    warning_signs = parsed.get("warning_signs") or []
    if safety.emergency_warnings:
        for w in safety.emergency_warnings:
            if w not in warning_signs:
                warning_signs.insert(0, w)

    return {
        "age_group": age_group,
        "symptoms": symptoms,
        "duration": duration,
        "severity": severity,
        "additional_info": additional_info,
        "summary_text": parsed.get("summary_text", ""),
        "educational_guidance": parsed.get("educational_guidance", ""),
        "warning_signs": warning_signs,
        "recommended_care": parsed.get("recommended_care", ""),
        "reasoning_explanation": parsed.get("reasoning_explanation", safety.reasoning_summary),
        "follow_up_questions": parsed.get("follow_up_questions", []),
        "risk_level": safety.risk_level,
        "is_minor_context": safety.is_minor_context,
        "provider_used": cfg["provider"],
        "model_used": cfg["model"],
    }
