import os
import time
import logging
from typing import Dict, Any

from services.groq_client import GroqClient
from utils.json_parser import validate_and_parse_intent_json

logger = logging.getLogger(__name__)

class IntentAgent:
    
    STRICT_MAPPING = {
        "pest_disease": ["pest", "rag", "weather", "market", "orchestrator"],
        "weather": ["weather", "orchestrator"],
        "market": ["market", "orchestrator"],
        "irrigation": ["rag", "weather", "orchestrator"],
        "general": ["rag", "orchestrator"]
    }

    def __init__(self):
        self.groq_client = GroqClient(model="openai/gpt-oss-20b", temperature=0.0)
        self.prompt_template = self._load_prompt()

    def _load_prompt(self) -> str:
        prompt_path = os.path.join(os.path.dirname(__file__), "..", "prompts", "intent_prompt.txt")
        try:
            with open(prompt_path, "r", encoding="utf-8") as f:
                return f.read()
        except FileNotFoundError:
            logger.error(f"Prompt file missing at {prompt_path}")
            return "Classify this query. Query: {query}"

    def process(self, query: str) -> Dict[str, Any]:
        start_time = time.time()
        
        try:
            system_prompt = "You are a highly reliable JSON-only routing assistant for an agricultural multi-agent system."
            user_prompt = self.prompt_template.replace("{query}", query)
            
            raw_response = self.groq_client.generate_json(system_prompt, user_prompt)
            
            parsed_json = validate_and_parse_intent_json(raw_response)
            
            intent = parsed_json.get("intent", "").lower()
            
            if intent not in self.STRICT_MAPPING:
                logger.warning(f"Invalid intent '{intent}'. Enforcing fallback to 'general'.")
                intent = "general"
                
            activate_agents = self.STRICT_MAPPING[intent]
            
            latency_ms = int((time.time() - start_time) * 1000)
            
            return {
                "intent": intent,
                "activate_agents": activate_agents,
                "latency_ms": latency_ms
            }
            
        except Exception as e:
            logger.error(f"IntentAgent execution failed: {str(e)}")
            return {
                "intent": "general",
                "activate_agents": self.STRICT_MAPPING["general"],
                "error": str(e),
                "latency_ms": int((time.time() - start_time) * 1000)
            }