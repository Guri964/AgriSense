import unittest
import time
from unittest.mock import patch, MagicMock
from agents.orchestrator_agent import OrchestratorAgent

class TestOrchestratorAgent(unittest.TestCase):

    def setUp(self):
        # Create fast mock agents
        self.mock_pest = MagicMock()
        self.mock_pest.process.return_value = {"disease_class": "Tomato_Late_blight", "confidence_score": 0.95, "latency_ms": 100}
        
        self.mock_rag = MagicMock()
        self.mock_rag.process.return_value = {"advisory_points": ["Use copper fungicide"], "latency_ms": 200}
        
        self.mock_weather = MagicMock()
        self.mock_weather.process.return_value = {"weather_risk_score": 8, "risk_modifier": "Upgrade", "latency_ms": 150}
        
        self.mock_market = MagicMock()
        self.mock_market.process.return_value = {"economic_decision": "TREAT", "roi_multiplier": 4.5, "latency_ms": 250}

        self.agent = OrchestratorAgent(
            pest_agent=self.mock_pest,
            rag_agent=self.mock_rag,
            weather_agent=self.mock_weather,
            market_agent=self.mock_market
        )

    @patch('services.groq_client.GroqClient.generate_json')
    def test_successful_parallel_execution(self, mock_groq):
        # Mock final synthesis output
        mock_groq.return_value = """
        {
            "detected_disease": "Tomato_Late_blight",
            "confidence_score": 0.95,
            "weather_risk_score": 8,
            "weather_modifier": "Upgrade",
            "economic_decision": "TREAT",
            "roi_multiplier": 4.5,
            "treatment_advisory": ["Use copper fungicide"],
            "climate_advisory": "High humidity expected.",
            "final_farmer_action_plan": ["1", "2", "3", "4", "5"]
        }
        """
        
        result = self.agent.process(
            query="My tomatoes have spots.",
            image_path="dummy.jpg",
            crop="Tomato",
            lat=28.0,
            lon=77.0,
            location="Delhi",
            active_agents=["pest", "rag", "weather", "market"]
        )

        # Assert all parallel functions were called
        self.mock_pest.process.assert_called_once()
        self.mock_rag.process.assert_called_once()
        self.mock_weather.process.assert_called_once()
        self.mock_market.process.assert_called_once()

        # Assert latencies are captured
        self.assertIn("pest_agent", result["agent_latencies"])
        self.assertIn("total_latency_ms", result)
        self.assertEqual(result["detected_disease"], "Tomato_Late_blight")

    @patch('services.groq_client.GroqClient.generate_json')
    def test_agent_timeout_handling(self, mock_groq):
        # Force the market agent to sleep longer than the timeout
        def slow_market(*args, **kwargs):
            time.sleep(2)
            return {}
        
        self.mock_market.process.side_effect = slow_market
        self.agent.timeout_seconds = 1 # Set orchestrator timeout to 1 second
        
        mock_groq.return_value = '{"final_farmer_action_plan": ["Failed gracefully"]}'

        result = self.agent.process(
            query="Timeout test",
            image_path="dummy.jpg",
            crop="Tomato",
            lat=28.0,
            lon=77.0,
            location="Delhi",
            active_agents=["market"]
        )
        
        # Verify Groq was still called despite the timeout
        mock_groq.assert_called_once()

    @patch('services.groq_client.GroqClient.generate_json', side_effect=Exception("Groq Synthesis Failed"))
    def test_synthesis_failure_fallback(self, mock_groq):
        result = self.agent.process(
            query="Error test",
            image_path="dummy.jpg",
            crop="Tomato",
            lat=28.0,
            lon=77.0,
            location="Delhi",
            active_agents=["pest"]
        )
        
        # Ensure it falls back gracefully
        self.assertIn("A critical system error occurred", result["final_farmer_action_plan"][0])
        self.assertEqual(result["economic_decision"], "Consult Local Expert")

if __name__ == '__main__':
    unittest.main()