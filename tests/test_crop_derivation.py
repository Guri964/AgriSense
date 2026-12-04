"""
Tests for the approved AI-detected Crop Workflow (item 11) and the
weather-risk integration (item 9):

  * derive_crop() for ALL 15 classes in models/classes.json + unsupported labels
  * OrchestratorAgent._resolve_crop() — ai_detected / farmer_corrected /
    farmer_provided / crop_required fallback
  * OrchestratorAgent._apply_weather_modifier() — one-step bounded ladder
  * MarketAgent Pepper (Bell) -> Capsicum alias + empty-crop guard
  * End-to-end orchestrator run with mocked agents: crop resolved before
    Market/RAG, weather modifier applied to overall risk, resolved crop stored
    in the plan and passed to the PDF generator
  * Chatbot system prompt carries the crop + provenance
  * PDF report renders the crop with its provenance suffix

No network calls; no real model inference; DB/PDF layers mocked or cleaned up.
"""
import json
import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

os.environ.setdefault("GROQ_API_KEY", "test-key-crop")

from agents.pest_agent import derive_crop
from agents.orchestrator_agent import OrchestratorAgent
from agents.market_agent import MarketAgent
from services.chatbot_service import ChatbotService

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Explicit expectations for every class in models/classes.json.
EXPECTED_CROPS = {
    "Pepper__bell___Bacterial_spot": "Pepper (Bell)",
    "Pepper__bell___healthy": "Pepper (Bell)",
    "Potato___Early_blight": "Potato",
    "Potato___Late_blight": "Potato",
    "Potato___healthy": "Potato",
    "Tomato_Bacterial_spot": "Tomato",
    "Tomato_Early_blight": "Tomato",
    "Tomato_Late_blight": "Tomato",
    "Tomato_Leaf_Mold": "Tomato",
    "Tomato_Septoria_leaf_spot": "Tomato",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Tomato",
    "Tomato__Target_Spot": "Tomato",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Tomato",
    "Tomato__Tomato_mosaic_virus": "Tomato",
    "Tomato_healthy": "Tomato",
}


# ------------------------------------------------- all 15 model classes
def test_expected_map_covers_exactly_the_model_classes():
    with open(os.path.join(REPO_ROOT, "models", "classes.json")) as f:
        classes = json.load(f)
    assert sorted(classes) == sorted(EXPECTED_CROPS.keys())


@pytest.mark.parametrize("disease_class,expected_crop", sorted(EXPECTED_CROPS.items()))
def test_derive_crop_for_every_model_class(disease_class, expected_crop):
    crop, supported = derive_crop(disease_class)
    assert supported is True
    assert crop == expected_crop


# ------------------------------------------------- unsupported classes
@pytest.mark.parametrize(
    "disease_class",
    ["Unknown_Disease", "", "   ", None, "NotAPlantClass", 123, "leaf spot"],
)
def test_derive_crop_unsupported_labels(disease_class):
    crop, supported = derive_crop(disease_class)
    assert supported is False
    assert crop is None


def test_derive_crop_generic_triple_underscore_fallback():
    # Future classes like "Wheat___Yellow_Rust" still derive their crop head.
    assert derive_crop("Wheat___Yellow_Rust") == ("Wheat", True)


def test_derive_crop_requires_prefix_boundary():
    # "PotatoX..." must NOT be mapped to "Potato" via the prefix map.
    crop, supported = derive_crop("PotatoX___Something")
    assert (crop, supported) == ("PotatoX", True)  # generic ___ fallback, not prefix map


# ------------------------------------------------- _resolve_crop (item 11)
def test_resolve_crop_ai_detected_when_farmer_blank():
    assert OrchestratorAgent._resolve_crop(None, "", "Tomato", True) == (
        "Tomato", "ai_detected", False,
    )


def test_resolve_crop_legacy_unknown_sentinel_treated_as_blank():
    assert OrchestratorAgent._resolve_crop(None, "Unknown", "Potato", True) == (
        "Potato", "ai_detected", False,
    )


def test_resolve_crop_farmer_correction_overrides_ai():
    assert OrchestratorAgent._resolve_crop(None, "Wheat", "Tomato", True) == (
        "Wheat", "farmer_corrected", False,
    )


def test_resolve_crop_case_insensitive_match_is_not_a_correction():
    assert OrchestratorAgent._resolve_crop(None, "tomato", "Tomato", True) == (
        "Tomato", "ai_detected", False,
    )


def test_resolve_crop_farmer_provided_when_ai_unsupported():
    assert OrchestratorAgent._resolve_crop(None, "Wheat", None, False) == (
        "Wheat", "farmer_provided", False,
    )


def test_resolve_crop_required_when_no_crop_available():
    assert OrchestratorAgent._resolve_crop(None, "", None, False) == ("", None, True)
    assert OrchestratorAgent._resolve_crop(None, None, None, False) == ("", None, True)
    assert OrchestratorAgent._resolve_crop(None, "Unknown", None, False) == ("", None, True)


# ------------------------------------------------- _apply_weather_modifier (item 9)
@pytest.mark.parametrize(
    "risk,modifier,expected",
    [
        ("Moderate", "Upgrade", "High"),
        ("High", "Upgrade", "Critical"),
        ("Critical", "Upgrade", "Critical"),      # capped
        ("Low", "Upgrade", "Moderate"),
        ("High", "Downgrade", "Moderate"),
        ("Low", "Downgrade", "Low"),              # floored
        ("Moderate", "Hold", "Moderate"),
        ("Moderate", "", "Moderate"),
        ("Moderate", None, "Moderate"),
        ("Weird Level", "Upgrade", "Weird Level"),  # unknown ladder entry
    ],
)
def test_apply_weather_modifier_ladder(risk, modifier, expected):
    assert OrchestratorAgent._apply_weather_modifier(None, risk, modifier) == expected


# ------------------------------------------------- market alias + empty guard (item 11)
def _market_stub():
    return SimpleNamespace(
        mandi_csv_path=os.path.join(REPO_ROOT, "knowledge_base", "source_docs", "mandi_prices.csv")
    )


def test_market_pepper_bell_maps_to_capsicum():
    result = MarketAgent._get_mandi_price(_market_stub(), "Pepper (Bell)", "Dindigul, Tamil Nadu")
    assert result["found"] is True
    assert "Dindigul" in result["market"]  # real Capsicum row matched


def test_market_pepper_alias_is_case_insensitive():
    result = MarketAgent._get_mandi_price(_market_stub(), "PEPPER (BELL)", "Dindigul, Tamil Nadu")
    assert result["found"] is True


def test_market_empty_crop_never_matches_rows():
    result = MarketAgent._get_mandi_price(_market_stub(), "", "Dindigul, Tamil Nadu")
    assert result == {"price_per_quintal": 0, "market": "Crop not specified", "found": False}
    result_none = MarketAgent._get_mandi_price(_market_stub(), None, "Dindigul, Tamil Nadu")
    assert result_none["found"] is False


# ------------------------------------------------- orchestrator end-to-end
def _mock_agents():
    pest = MagicMock()
    rag = MagicMock()
    weather = MagicMock()
    market = MagicMock()

    pest.process.return_value = {
        "agent": "pest_agent",
        "disease_class": "Tomato_Late_blight",
        "confidence_score": 0.7,
        "risk_level": "High",
        "crop_detected": "Tomato",
        "crop_supported": True,
        "latency_ms": 5,
    }
    weather.process.return_value = {
        "risk_modifier": "Upgrade",
        "weather_risk_score": 8,
        "climate_advisory": "Conducive conditions.",
        "latency_ms": 3,
    }
    market.process.return_value = {
        "economic_decision": "TREAT",
        "roi_multiplier": 4.0,
        "latency_ms": 2,
    }
    rag.process.return_value = {"advisory_points": ["Apply fungicide."], "latency_ms": 4}
    return pest, rag, weather, market


def _make_orchestrator():
    pest, rag, weather, market = _mock_agents()
    with patch.dict(os.environ, {"GROQ_API_KEY": "test-key-crop"}):
        orch = OrchestratorAgent(
            pest_agent=pest, rag_agent=rag, weather_agent=weather, market_agent=market
        )
    orch.groq_client = MagicMock()
    # Force the deterministic fallback plan so overall_risk_level reflects what
    # the synthesis prompt received (post weather-modifier).
    orch.groq_client.generate_json.side_effect = Exception("synthesis disabled in test")
    orch.db_service = MagicMock()
    orch.db_service.create_session.return_value = 4242
    return orch, pest, rag, weather, market


def test_orchestrator_ai_crop_flows_to_all_agents_and_weather_escalates_risk():
    orch, pest, rag, weather, market = _make_orchestrator()

    with patch("services.pdf_service.generate_report") as pdf_mock:
        plan = orch.process(
            query="spots on leaves",
            image_path="some_leaf.jpg",
            crop="",               # farmer left the optional field blank
            lat=28.6, lon=77.2,
            location="Karnal, Haryana",
            active_agents=[],
            user_email="",
            user_id=0,
        )

    # Crop derived from the AI detection (item 11)
    assert plan["crop"] == "Tomato"
    assert plan["crop_detected"] == "Tomato"
    assert plan["crop_source"] == "ai_detected"
    assert plan["crop_required"] is False

    # The SAME resolved crop reached Market, RAG, DB and PDF (item 11)
    assert market.process.call_args.args == ("Tomato", "Tomato_Late_blight", "Karnal, Haryana")
    assert rag.process.call_args.args == ("Tomato", "Tomato_Late_blight")
    assert orch.db_service.create_session.call_args.kwargs["crop_type"] == "Tomato"
    assert pdf_mock.call_args.args[1]["crop"] == "Tomato"

    # Weather Upgrade moved 0.70-confidence High -> Critical (item 9)
    # (0.7 -> High; Upgrade -> Critical; fallback plan echoes the risk level)
    assert plan["overall_risk_level"] == "Critical"


def test_orchestrator_farmer_correction_wins_and_reaches_market():
    orch, pest, rag, weather, market = _make_orchestrator()

    with patch("services.pdf_service.generate_report"):
        plan = orch.process(
            query="",
            image_path="some_leaf.jpg",
            crop="Wheat",           # farmer enters a different crop than detected
            lat=0.0, lon=0.0,
            location="Karnal, Haryana",
            active_agents=[],
            user_email="",
            user_id=0,
        )

    assert plan["crop"] == "Wheat"
    assert plan["crop_source"] == "farmer_corrected"
    assert plan["crop_detected"] == "Tomato"
    assert market.process.call_args.args[0] == "Wheat"
    assert rag.process.call_args.args[0] == "Wheat"


def test_orchestrator_crop_required_when_detection_fails_and_no_manual_crop():
    orch, pest, rag, weather, market = _make_orchestrator()
    pest.process.return_value = {
        "agent": "pest_agent",
        "disease_class": "Unknown_Disease",
        "confidence_score": 0.0,
        "crop_detected": None,
        "crop_supported": False,
        "error": "model failed",
        "latency_ms": 2,
    }

    with patch("services.pdf_service.generate_report"):
        plan = orch.process(
            query="",
            image_path="broken.jpg",
            crop="",
            lat=0.0, lon=0.0,
            location="Karnal, Haryana",
            active_agents=[],
            user_email="",
            user_id=0,
        )

    assert plan["crop_required"] is True
    assert plan["crop"] == ""
    assert plan["crop_source"] is None


def test_orchestrator_healthy_crop_not_escalated_by_weather():
    orch, pest, rag, weather, market = _make_orchestrator()
    pest.process.return_value = {
        "agent": "pest_agent",
        "disease_class": "Tomato_healthy",
        "confidence_score": 0.95,
        "risk_level": "Low",
        "crop_detected": "Tomato",
        "crop_supported": True,
        "latency_ms": 5,
    }

    with patch("services.pdf_service.generate_report"):
        plan = orch.process(
            query="",
            image_path="healthy.jpg",
            crop="",
            lat=0.0, lon=0.0,
            location="Karnal, Haryana",
            active_agents=[],
            user_email="",
            user_id=0,
        )

    # Healthy -> Low risk, and the weather Upgrade must NOT escalate it.
    assert plan["overall_risk_level"] == "Low"
    assert plan["crop"] == "Tomato"


# ------------------------------------------------- chatbot context (item 11)
def test_chatbot_prompt_includes_crop_with_source():
    svc = ChatbotService()
    svc.groq_client = MagicMock()
    svc.groq_client.generate_text.return_value = "Keep spraying."

    reply = svc.generate_reply(
        "What should I do next?",
        {
            "crop": "Potato",
            "crop_source": "ai_detected",
            "detected_disease": "Potato___Late_blight",
            "confidence_score": 0.9,
        },
        [],
    )

    assert reply == "Keep spraying."
    system_prompt = svc.groq_client.generate_text.call_args.args[0]
    assert "Crop: Potato (AI-detected)" in system_prompt


# ------------------------------------------------- PDF report suffix (item 11)
def test_pdf_report_shows_crop_with_ai_detected_suffix():
    from services.pdf_service import generate_report
    from pypdf import PdfReader

    plan = {
        "crop": "Pepper (Bell)",
        "crop_source": "ai_detected",
        "location": "Karnal, Haryana",
        "overall_risk_level": "High",
        "detected_disease": "Pepper__bell___Bacterial_spot",
        "confidence_score": 0.91,
        "weather_risk_score": 7,
        "weather_modifier": "Upgrade",
        "economic_decision": "TREAT",
        "roi_multiplier": 3.5,
        "treatment_advisory": ["Spray copper."],
        "climate_advisory": "Humid.",
        "final_farmer_action_plan": ["1. Remove infected leaves.", "2. Spray."],
        "clinical_advisory_paragraph": "Bacterial spot confirmed.",
        "agent_latencies": {"pest_agent": 10},
        "total_latency_ms": 100,
    }

    session_id = "crop-test-001"
    result = generate_report(session_id, plan)
    pdf_path = result["pdf_path"]
    try:
        text = "".join(page.extract_text() or "" for page in PdfReader(pdf_path).pages)
        assert "Pepper (Bell) (AI-detected)" in text
    finally:
        if os.path.exists(pdf_path):
            os.remove(pdf_path)
