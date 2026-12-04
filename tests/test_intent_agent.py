import unittest
from unittest.mock import patch, mock_open
import json
from agents.intent_agent import IntentAgent
from utils.json_parser import JSONValidationError

class TestIntentAgent(unittest.TestCase):

    @patch('os.getenv', return_value='fake_api_key')
    @patch('builtins.open', new_callable=mock_open, read_data='Query: "{query}"')
    def setUp(self, mock_file, mock_env):
        self.agent = IntentAgent()

    @patch('services.groq_client.GroqClient.generate_json')
    def test_process_pest_disease_intent(self, mock_generate_json):
        # Mock Groq API response
        mock_generate_json.return_value = json.dumps({
            "intent": "pest_disease",
            "activate_agents": ["pest", "rag", "weather", "market", "orchestrator"]
        })
        
        result = self.agent.process("My wheat leaves have yellow spots.")
        
        self.assertEqual(result["intent"], "pest_disease")
        self.assertEqual(len(result["activate_agents"]), 5)
        self.assertIn("latency_ms", result)
        self.assertNotIn("error", result)

    @patch('services.groq_client.GroqClient.generate_json')
    def test_process_invalid_intent_fallback(self, mock_generate_json):
        # Mock LLM hallucinating an intent
        mock_generate_json.return_value = json.dumps({
            "intent": "tractor_repair",
            "activate_agents": ["rag"]
        })
        
        result = self.agent.process("How do I fix my tractor engine?")
        
        # Should fallback to 'general'
        self.assertEqual(result["intent"], "general")
        self.assertEqual(result["activate_agents"], ["rag", "orchestrator"])

    @patch('services.groq_client.GroqClient.generate_json')
    def test_process_hallucinated_agents_override(self, mock_generate_json):
        # Mock LLM giving correct intent but wrong agents
        mock_generate_json.return_value = json.dumps({
            "intent": "weather",
            "activate_agents": ["pest", "weather", "orchestrator"]
        })
        
        result = self.agent.process("Is it going to rain tomorrow?")
        
        # Should strictly override agent list based on intent map
        self.assertEqual(result["intent"], "weather")
        self.assertEqual(result["activate_agents"], ["weather", "orchestrator"])

    @patch('services.groq_client.GroqClient.generate_json')
    def test_process_api_failure_fallback(self, mock_generate_json):
        # Mock total API failure
        mock_generate_json.side_effect = Exception("Groq API Timeout")
        
        result = self.agent.process("Hello")
        
        self.assertEqual(result["intent"], "general")
        self.assertEqual(result["activate_agents"], ["rag", "orchestrator"])
        self.assertIn("error", result)

    def test_json_parser_validation(self):
        from utils.json_parser import validate_and_parse_intent_json
        
        with self.assertRaises(JSONValidationError):
            validate_and_parse_intent_json('{"intent": "general"}') # Missing activate_agents
            
        with self.assertRaises(JSONValidationError):
            validate_and_parse_intent_json('{"activate_agents": []}') # Missing intent

if __name__ == '__main__':
    unittest.main()