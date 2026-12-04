import logging
from typing import List, Dict, Any
from services.groq_client import GroqClient

logger = logging.getLogger(__name__)

class ChatbotService:
    """
    Context-Aware Chatbot Service using Groq LLaMA 3.
    Injects current detection session data into the system prompt and returns plain text.
    """
    def __init__(self):
        # Slightly higher temperature for conversational flexibility, but bounded.
        self.groq_client = GroqClient(model="openai/gpt-oss-20b", temperature=0.3)

    def generate_reply(self, user_message: str, session_context: Dict[str, Any], history: List[Dict[str, str]]) -> str:
        """
        Generates a plain text context-aware response from the LLM.
        """
        if not user_message or not user_message.strip():
            return "Please enter a valid message."

        # Extract essential context safely
        disease = session_context.get("detected_disease", "Unknown Disease")
        confidence = session_context.get("confidence_score", 0.0) * 100
        weather_risk = session_context.get("weather_risk_score", "N/A")
        market_decision = session_context.get("economic_decision", "N/A")
        clinical_advisory = session_context.get("clinical_advisory_paragraph", "No clinical advisory available.")
        # Crop + provenance (approved AI-detected crop workflow)
        crop = session_context.get("crop") or "Unknown"
        _source_labels = {
            "ai_detected": "AI-detected",
            "farmer_corrected": "farmer-corrected",
            "farmer_provided": "farmer-provided",
        }
        _crop_source = session_context.get("crop_source")
        crop_label = f"{crop}" + (f" ({_source_labels[_crop_source]})" if _crop_source in _source_labels else "")
        
        # Format the 5-point plan safely
        action_plan_raw = session_context.get("final_farmer_action_plan", [])
        action_plan_str = "\n".join(action_plan_raw) if isinstance(action_plan_raw, list) else str(action_plan_raw)

        # Build dynamic system prompt
        system_prompt = f"""
        You are the AgriSense AI Agricultural Assistant. 
        You are currently assisting a farmer who just received a diagnostic report. 
        
        CURRENT SESSION CONTEXT:
        - Detected Disease: {disease} ({confidence:.1f}% confidence)
        - Crop: {crop_label}
        - Weather Risk Score: {weather_risk}/10
        - Economic Recommendation: {market_decision}
        - Clinical Advisory: {clinical_advisory}
        - Recommended Action Plan:
        {action_plan_str}
        
        YOUR RULES:
        1. Base your answers strictly on the CURRENT SESSION CONTEXT provided above.
        2. Give practical, farmer-friendly recommendations.
        3. Do NOT hallucinate treatments or chemicals not relevant to the context.
        4. If the user asks something completely unrelated to agriculture, politely steer them back to farming and crop management.
        5. Keep responses concise (under 4-5 sentences).
        6. Respond directly in natural plain text. Do NOT use JSON formatting.
        """

        # Format chat history for the LLM prompt
        history_text = "Recent Conversation History:\n"
        for msg in history[-10:]:  # Strictly limit to last 10 messages for token management
            role = "Farmer" if msg["role"] == "user" else "AgriSense AI"
            history_text += f"{role}: {msg['content']}\n"
            
        user_prompt = f"{history_text}\nFarmer: {user_message}\n\nAgriSense AI:"

        try:
            # Generate raw text instead of JSON
            raw_response = self.groq_client.generate_text(system_prompt, user_prompt, max_tokens=300)
            return raw_response.strip()
            
        except Exception as e:
            logger.error(f"Chatbot Service failed: {str(e)}")
            return "I apologize, but I am currently experiencing a connection timeout. Please try asking your question again in a moment."