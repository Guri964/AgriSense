"""
Item 1 (critical runtime initialization): when startup fails — here simulated
by removing GROQ_API_KEY — main.py must end in a clean state:

  * AGENTS_READY is False and INIT_ERROR explains the cause
  * every agent name is bound (None), so no NameError can occur later
  * /api/analyze answers 503 with a clear JSON error instead of crashing

This reloads main.py with the real (unpatched) constructors; IntentAgent is
constructed first and fails fast on the missing key, so no ML weights are
loaded and no network calls are made.
"""
import importlib
import os


def test_failed_startup_disables_agents_and_returns_503():
    saved_key = os.environ.pop("GROQ_API_KEY", None)
    try:
        import main
        importlib.reload(main)

        # Clean failed state: flag off, error captured, all names bound.
        assert main.AGENTS_READY is False
        assert main.INIT_ERROR is not None
        assert "api_key" in main.INIT_ERROR.lower()
        assert main.intent_agent is None
        assert main.pest_agent is None
        assert main.rag_agent is None
        assert main.weather_agent is None
        assert main.market_agent is None
        assert main.orchestrator_agent is None
        assert main.chatbot_service is None

        # The route answers a clear 503 instead of raising NameError.
        client = main.app.test_client()
        with client.session_transaction() as s:
            s["user_id"] = 1
        resp = client.post("/api/analyze", data={}, content_type="multipart/form-data")
        assert resp.status_code == 503
        assert "startup failed" in resp.get_json()["error"]

        # Chat endpoint degrades the same way.
        resp = client.post("/api/chat", json={"message": "hi"})
        assert resp.status_code == 503
        assert "reply" in resp.get_json()
    finally:
        if saved_key is not None:
            os.environ["GROQ_API_KEY"] = saved_key
