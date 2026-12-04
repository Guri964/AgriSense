import json
import re
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

class JSONParsingError(Exception):
    pass

class JSONValidationError(Exception):
    pass

def extract_json_from_text(text: str) -> str:
    """
    Strips markdown formatting if the LLM leaked it.
    """
    text = text.strip()
    
    # Check for markdown code blocks (using string multiplication to avoid UI parser bugs)
    backticks = "`" * 3
    pattern = rf"{backticks}(?:json)?(.*?){backticks}"
    
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
        
    return text

def validate_and_parse_intent_json(raw_text: str) -> Dict[str, Any]:
    """
    Parses string to JSON and validates the required schema for the Intent Agent.
    """
    clean_text = extract_json_from_text(raw_text)
    
    try:
        data = json.loads(clean_text)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to decode JSON. Raw text: {clean_text}")
        raise JSONParsingError(f"Invalid JSON format: {str(e)}")

    if not isinstance(data, dict):
        raise JSONValidationError("Parsed JSON is not an object/dictionary.")

    if "intent" not in data:
        raise JSONValidationError("Missing required key: 'intent'")
        
    if "activate_agents" not in data:
        raise JSONValidationError("Missing required key: 'activate_agents'")

    if not isinstance(data["activate_agents"], list):
        raise JSONValidationError("'activate_agents' must be a list of strings.")

    return data