import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

# Add backend directory to sys.path
BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

import database  # noqa: E402
from app import app  # noqa: E402
from ai_agent import perceive_input, understand_nlu, load_knowledge_base  # noqa: E402
from safety_engine import evaluate_safety  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db_file = tmp_path / "test_curaai.db"
    monkeypatch.setenv("CURAAI_DB_PATH", str(db_file))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    database.init_db(db_file)
    with TestClient(app) as tc:
        yield tc


def test_health_endpoint(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["database"] == "connected"
    assert data["credentials_configured"] is False


def test_settings_masks_api_key(client):
    res = client.put(
        "/api/settings",
        json={"ai_provider": "gemini", "model": "gemini-2.5-flash", "api_key": "AIzaSyTestSecretKey123456"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["active_provider"] == "gemini"
    gem = data["providers"]["gemini"]
    assert gem["has_api_key"] is True
    assert "AIzaSyTestSecretKey123456" not in str(data)
    assert "•" in gem["api_key_masked"]


def test_missing_api_key_returns_structured_error(client):
    res = client.post("/api/chat", json={"message": "What is dehydration?"})
    assert res.status_code == 400
    detail = res.json()["detail"]
    assert detail["code"] == "MISSING_API_KEY"
    assert len(detail["troubleshooting"]) > 0


def test_emergency_safety_engine_and_offline_alert(client):
    safety = evaluate_safety("I have severe chest pain and difficulty breathing.")
    assert safety.risk_level == "emergency"
    assert "Cardiac / Respiratory Emergency" in safety.emergency_categories

    # Even when API key is missing, error payload carries emergency safety alert
    res = client.post("/api/chat", json={"message": "I have severe chest pain and difficulty breathing."})
    assert res.status_code == 400
    detail = res.json()["detail"]
    assert len(detail["safety_alert"]) >= 1


def test_safety_boundary_and_minor_detection():
    boundary = evaluate_safety("Can you prescribe medication for my fever?")
    assert "prescription_request" in boundary.boundary_flags
    assert boundary.risk_level == "caution"

    minor = evaluate_safety("My 10 year old child has a mild cough.", age_group="Child / Minor (Under 18)")
    assert minor.is_minor_context is True


def test_perception_spelling_normalization_and_nlu_context():
    kb = load_knowledge_base()
    p1 = perceive_input("I have a hedache.")
    assert p1.spelling_corrections.get("hedache") == "headache"

    nlu1 = understand_nlu(p1, [], kb)
    assert "headache" in nlu1.detected_symptoms
    assert nlu1.intent == "symptom_guidance"

    history = [
        {"role": "user", "content": "I have a headache."},
        {"role": "assistant", "content": "How long has the headache lasted?"},
    ]
    p2 = perceive_input("It started yesterday.")
    nlu2 = understand_nlu(p2, history, kb)
    assert nlu2.is_follow_up is True
    assert "yesterday" in nlu2.duration_mentions


def test_chat_with_mocked_llm_persistence_and_pdf_export(client):
    client.put(
        "/api/settings",
        json={"ai_provider": "gemini", "api_key": "fake-key-for-mock-test"},
    )

    with patch("ai_agent._call_gemini", new_callable=AsyncMock) as mock_gemini:
        mock_gemini.return_value = "## Dehydration Overview\nDehydration occurs when fluid loss exceeds intake."
        r1 = client.post("/api/chat", json={"message": "What is dehydration?"})
        assert r1.status_code == 200
        body1 = r1.json()
        conv_id = body1["conversation_id"]
        assert "Dehydration Overview" in body1["assistant_message"]["content"]

        # Follow-up turn remembers conversation
        mock_gemini.return_value = "Since it started yesterday, keep monitoring hydration and rest."
        r2 = client.post("/api/chat", json={"conversation_id": conv_id, "message": "It started yesterday."})
        assert r2.status_code == 200

    # Verify SQLite persistence
    conv = client.get(f"/api/conversations/{conv_id}").json()["conversation"]
    assert len(conv["messages"]) == 4

    # Verify PDF export generates valid PDF header
    pdf_res = client.get(f"/api/conversations/{conv_id}/pdf")
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert pdf_res.content[:4] == b"%PDF"


def test_invalid_api_key_and_timeout_error_mapping(client):
    client.put("/api/settings", json={"ai_provider": "gemini", "api_key": "bad-key"})

    fake_resp = httpx.Response(status_code=401, text="API key not valid")
    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=fake_resp):
        test_res = client.post("/api/ai/test").json()
        assert test_res["connected"] is False
        assert test_res["error_code"] == "INVALID_API_KEY"

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, side_effect=httpx.ReadTimeout("timeout")):
        timeout_res = client.post("/api/ai/test").json()
        assert timeout_res["connected"] is False
        assert timeout_res["error_code"] == "PROVIDER_TIMEOUT"


def test_wellness_crud_and_data_deletion(client):
    create_res = client.post(
        "/api/wellness",
        json={
            "record_date": "2026-12-03",
            "sleep_hours": 7.5,
            "hydration_liters": 2.2,
            "activity_minutes": 35,
            "mood": "Good",
            "notes": "Felt rested",
        },
    )
    assert create_res.status_code == 200
    rec_id = create_res.json()["record"]["id"]

    upd_res = client.put(
        f"/api/wellness/{rec_id}",
        json={
            "record_date": "2026-12-03",
            "sleep_hours": 8.0,
            "hydration_liters": 2.5,
            "activity_minutes": 40,
            "mood": "Calm",
            "notes": "Updated log",
        },
    )
    assert upd_res.status_code == 200
    assert upd_res.json()["record"]["sleep_hours"] == 8.0

    del_res = client.delete(f"/api/wellness/{rec_id}")
    assert del_res.status_code == 200
    assert client.get("/api/wellness").json()["records"] == []

    # Create another record and wipe everything via /api/data
    client.post(
        "/api/wellness",
        json={
            "record_date": "2026-12-03",
            "sleep_hours": 7.0,
            "hydration_liters": 2.0,
            "activity_minutes": 20,
            "mood": "Okay",
            "notes": "",
        },
    )
    wipe = client.delete("/api/data")
    assert wipe.status_code == 200
    assert wipe.json()["summary"]["wellness_records_deleted"] == 1


def test_knowledge_base_search(client):
    res = client.get("/api/knowledge-base?q=dehydration")
    assert res.status_code == 200
    data = res.json()
    assert len(data["articles"]) >= 1
    assert any("NHS" in str(a["sources"]) for a in data["articles"])
