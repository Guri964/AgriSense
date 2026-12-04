import unittest
import os
import json
from unittest.mock import patch, mock_open, MagicMock
from agents.market_agent import MarketAgent

class TestMarketAgent(unittest.TestCase):

    def setUp(self):
        # Safely patch env vars so we don't break HuggingFace/Torch internals, 
        # and patch ChromaDB + SentenceTransformers to prevent model downloads during tests.
        with patch('chromadb.PersistentClient'), \
             patch('chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction'), \
             patch.dict(os.environ, {"GROQ_API_KEY": "mock_key"}):
            self.agent = MarketAgent(mandi_csv_path="dummy_mandi.csv")

    @patch("builtins.open", new_callable=mock_open, read_data="state,district,market,crop,price\nHaryana,Rewari,Rewari Mandi,tomato,1950\n")
    @patch("os.path.exists", return_value=True)
    def test_exact_mandi_match(self, mock_exists, mock_file):
        """Test if the agent finds the exact district match."""
        # Use just the district name so it correctly matches the CSV column
        result = self.agent._get_mandi_price("tomato", "Rewari")
        self.assertTrue(result["found"])
        self.assertEqual(result["price_per_quintal"], 1950.0)
        self.assertEqual(result["market"], "Rewari Mandi")

    @patch("builtins.open", new_callable=mock_open, read_data="state,district,market,crop,price\nKarnataka,Bangalore,Kolar,tomato,2100\n")
    @patch("os.path.exists", return_value=True)
    def test_fallback_mandi_price(self, mock_exists, mock_file):
        """Test if the agent falls back to national/regional average when district isn't found."""
        result = self.agent._get_mandi_price("tomato", "Rewari")
        self.assertFalse(result["found"])
        self.assertEqual(result["price_per_quintal"], 2100.0)
        self.assertIn("Fallback", result["market"])

    @patch("os.path.exists", return_value=False)
    def test_missing_csv_file(self, mock_exists):
        """Test fallback when CSV file is completely missing."""
        result = self.agent._get_mandi_price("tomato", "Rewari")
        self.assertFalse(result["found"])
        self.assertEqual(result["price_per_quintal"], 2200)
        self.assertIn("Estimated", result["market"])

    def test_chromadb_unavailable(self):
        """Test treatment context fallback when ChromaDB is unavailable."""
        self.agent.db_available = False
        context = self.agent._retrieve_treatment_context("Tomato_Late_blight")
        self.assertEqual(context, "Standard broad-spectrum fungicide/pesticide.")

    @patch.object(MarketAgent, '_get_mandi_price', return_value={"price_per_quintal": 1950, "market": "Rewari", "found": True})
    @patch.object(MarketAgent, '_retrieve_treatment_context', return_value="Use Copper Fungicide")
    @patch('services.groq_client.GroqClient.generate_json', side_effect=Exception("Groq API Timeout"))
    def test_groq_failure_fallback(self, mock_groq, mock_context, mock_mandi):
        """Test if the agent returns a safe JSON structure when Groq LLM fails."""
        result = self.agent.process("Tomato", "Tomato_Late_blight", "Rewari")
        
        self.assertIn("error", result)
        self.assertEqual(result["mandi_price_current"], "₹1950 / quintal (Rewari)")
        self.assertEqual(result["economic_decision"], "Consult local agronomist for cost-benefit analysis.")
        self.assertEqual(result["roi_multiplier"], 0.0)

if __name__ == '__main__':
    unittest.main()