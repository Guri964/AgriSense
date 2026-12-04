"""
Route-level tests for approved Phase 1 fixes:

  item 1  -> 503 JSON when agent initialization failed (no NameError 500s)
  item 5  -> server-side image validation, 10 MB upload cap, JSON 413
  item 6  -> authentication on /api/analytics/stats and ownership check on
             /report/download/<session_id>
  item 7  -> no hardcoded default secret key, MAX_CONTENT_LENGTH configured
  item 10 -> IntentAgent is NOT called when an image is provided

All external services (Groq, ML models, ChromaDB) are mocked; no network calls.
"""
import io
import os
import importlib
from unittest.mock import patch

import pytest
from PIL import Image

# GroqClient must be able to construct (no API calls are made in these tests).
os.environ.setdefault("GROQ_API_KEY", "test-key-routes")


def _png_bytes(size=64):
    buf = io.BytesIO()
    Image.new("RGB", (size, size), (34, 139, 34)).save(buf, format="PNG")
    return buf.getvalue()


def _login(client, user_id=1):
    with client.session_transaction() as s:
        s["user_id"] = user_id
        s["email"] = "route-test@example.com"
        s["username"] = "Route Tester"


@pytest.fixture(scope="module")
def app_module():
    """Import main.py with every agent constructor mocked out."""
    patchers = [
        patch("agents.intent_agent.IntentAgent"),
        patch("agents.pest_agent.PestDetectionAgent"),
        patch("agents.rag_agent.KnowledgeRAGAgent"),
        patch("agents.weather_agent.WeatherAgent"),
        patch("agents.market_agent.MarketAgent"),
        patch("agents.orchestrator_agent.OrchestratorAgent"),
        patch("services.chatbot_service.ChatbotService"),
    ]
    for p in patchers:
        p.start()
    try:
        import main
        # Re-execute main with the patched constructors so this module works
        # regardless of which test file imported main first.
        importlib.reload(main)

        main.app.config["TESTING"] = True
        main.orchestrator_agent.process.return_value = {
            "detected_disease": "Tomato___Late_blight",
            "confidence_score": 0.93,
            "overall_risk_level": "High",
            "crop": "Tomato",
            "crop_source": "ai_detected",
        }
        yield main
    finally:
        for p in patchers:
            p.stop()


@pytest.fixture(scope="module")
def client(app_module):
    return app_module.app.test_client()


# ---------------------------------------------------------------- item 1
def test_analyze_returns_503_when_agents_not_ready(app_module, client):
    _login(client)
    ready, err = app_module.AGENTS_READY, app_module.INIT_ERROR
    app_module.AGENTS_READY = False
    app_module.INIT_ERROR = "simulated startup failure"
    try:
        resp = client.post("/api/analyze", data={}, content_type="multipart/form-data")
        assert resp.status_code == 503
        body = resp.get_json()
        assert "startup failed" in body["error"]
        assert body["detail"] == "simulated startup failure"
    finally:
        app_module.AGENTS_READY, app_module.INIT_ERROR = ready, err


def test_chat_returns_503_with_reply_when_agents_not_ready(app_module, client):
    _login(client)
    ready = app_module.AGENTS_READY
    app_module.AGENTS_READY = False
    try:
        resp = client.post("/api/chat", json={"message": "hello"})
        assert resp.status_code == 503
        assert "reply" in resp.get_json()
    finally:
        app_module.AGENTS_READY = ready


# ---------------------------------------------------------------- item 5
def test_analyze_rejects_corrupt_image_and_cleans_up(app_module, client):
    _login(client)
    uploads = app_module.UPLOAD_FOLDER
    before = set(os.listdir(uploads))
    resp = client.post(
        "/api/analyze",
        data={"image": (io.BytesIO(b"definitely not an image"), "leaf.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert "not a valid image" in resp.get_json()["error"].lower()
    # The rejected file must not remain in static/uploads
    assert set(os.listdir(uploads)) == before


def test_analyze_rejects_oversized_upload_with_json_413(app_module, client):
    _login(client)
    big = io.BytesIO(b"0" * (11 * 1024 * 1024))  # 11 MB > 10 MB cap
    resp = client.post(
        "/api/analyze",
        data={"image": (big, "big.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 413
    assert "too large" in resp.get_json()["error"].lower()


def test_analyze_accepts_valid_png(app_module, client):
    _login(client)
    resp = client.post(
        "/api/analyze",
        data={
            "image": (io.BytesIO(_png_bytes()), "leaf.png"),
            "crop": "",
            "location": "Karnal, Haryana",
            "email": "route-test@example.com",
            "lat": "28.6139",
            "lon": "77.2090",
            "query": "dark spots on leaves",
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["detected_disease"] == "Tomato___Late_blight"


# ---------------------------------------------------------------- item 10
def test_intent_agent_not_called_when_image_provided(app_module, client):
    _login(client)
    app_module.intent_agent.process.reset_mock()
    resp = client.post(
        "/api/analyze",
        data={
            "image": (io.BytesIO(_png_bytes()), "leaf.png"),
            "crop": "",
            "location": "Karnal, Haryana",
            "email": "route-test@example.com",
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    app_module.intent_agent.process.assert_not_called()
    assert app_module.orchestrator_agent.process.called
    # Crop is passed through as an empty string for AI derivation downstream
    assert app_module.orchestrator_agent.process.call_args.kwargs["crop"] == ""


# ---------------------------------------------------------------- item 6
def test_analytics_stats_requires_authentication(app_module):
    # Fresh client: no session cookie carried over from earlier tests.
    fresh = app_module.app.test_client()
    resp = fresh.get("/api/analytics/stats")
    assert resp.status_code == 401
    assert "error" in resp.get_json()


def test_analytics_stats_returns_payload_when_logged_in(client):
    _login(client, user_id=1)
    resp = client.get("/api/analytics/stats")
    assert resp.status_code == 200
    body = resp.get_json()
    assert "total_scans" in body
    assert "disease_distribution" in body
    assert "recent_activity" in body


def test_report_download_requires_login(app_module):
    # Fresh client: no session cookie carried over from earlier tests.
    fresh = app_module.app.test_client()
    resp = fresh.get("/report/download/1")
    assert resp.status_code == 302
    assert "/login" in resp.headers.get("Location", "")


def test_report_download_forbidden_for_non_owner(app_module, client):
    sid = app_module.db_service.create_session(
        user_id=987654,
        crop_type="Tomato",
        image_path="",
        disease_result="{}",
        weather_risk="{}",
        market_rec="{}",
        action_plan="{}",
    )
    _login(client, user_id=1)  # a different user
    resp = client.get(f"/report/download/{sid}")
    assert resp.status_code == 403


def test_report_download_returns_pdf_to_owner(app_module, client):
    sid = app_module.db_service.create_session(
        user_id=1,
        crop_type="Potato",
        image_path="",
        disease_result="{}",
        weather_risk="{}",
        market_rec="{}",
        action_plan="{}",
    )
    pdf_path = os.path.join(app_module.PDF_OUTPUT_DIR, f"agrisense_report_{sid}.pdf")
    with open(pdf_path, "wb") as f:
        f.write(b"%PDF-1.4 fake report for test")
    try:
        _login(client, user_id=1)
        resp = client.get(f"/report/download/{sid}")
        assert resp.status_code == 200
        assert resp.data.startswith(b"%PDF")
    finally:
        if os.path.exists(pdf_path):
            os.remove(pdf_path)


def test_report_download_unknown_session_404(app_module, client):
    _login(client, user_id=1)
    resp = client.get("/report/download/999999999")
    assert resp.status_code == 404


# ---------------------------------------------------------------- item 7
def test_secret_key_is_not_the_hardcoded_default(app_module):
    assert app_module.app.secret_key
    assert app_module.app.secret_key != "agrisense_super_secret_key_2026"


def test_max_content_length_is_10mb(app_module):
    assert app_module.app.config["MAX_CONTENT_LENGTH"] == 10 * 1024 * 1024
