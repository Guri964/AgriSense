import unittest
import os
import shutil
from services.pdf_service import generate_report, PDF_OUTPUT_DIR

class TestPDFService(unittest.TestCase):

    def setUp(self):
        self.session_id = "test_12345"
        self.mock_image_path = "tests/test_heatmap.jpg"
        
        # Create a dummy image file
        try:
            from PIL import Image
            img = Image.new('RGB', (100, 100), color='red')
            img.save(self.mock_image_path)
        except ImportError:
            pass

        self.valid_plan = {
            "location": "Pune, Maharashtra",
            "crop": "Tomato",
            "overall_risk_level": "High",
            "detected_disease": "Tomato_Late_blight",
            "confidence_score": 0.88,
            "weather_risk_score": 7,
            "weather_modifier": "Upgrade",
            "climate_advisory": "Rain expected.",
            "economic_decision": "TREAT",
            "roi_multiplier": 3.2,
            "final_farmer_action_plan": ["Action 1", "Action 2"],
            "clinical_advisory_paragraph": "This is a dynamic clinical summary from Groq.",
            "raw_agent_outputs": {
                "detection": {"heatmap_path": self.mock_image_path},
                "market": {"mandi_price_current": "₹2000", "treatment_cost_per_acre": "₹1000"},
                "weather": {}
            }
        }

    def tearDown(self):
        # Cleanup mock image and generated PDF
        if os.path.exists(self.mock_image_path):
            os.remove(self.mock_image_path)
            
        pdf_path = os.path.join(PDF_OUTPUT_DIR, f"agrisense_report_{self.session_id}.pdf")
        if os.path.exists(pdf_path):
            os.remove(pdf_path)

    def test_pdf_generation_success(self):
        """Test if PDF is created successfully with all data and heatmap."""
        result = generate_report(self.session_id, self.valid_plan)
        
        self.assertIsNotNone(result.get("pdf_path"))
        self.assertTrue(os.path.exists(result["pdf_path"]))
        self.assertEqual(result["download_url"], f"/report/download/{self.session_id}")

    def test_pdf_missing_heatmap_graceful(self):
        """Test PDF generation when heatmap image is completely missing."""
        self.valid_plan["raw_agent_outputs"]["detection"]["heatmap_path"] = "non_existent.jpg"
        
        result = generate_report(self.session_id, self.valid_plan)
        
        # PDF should still generate successfully
        self.assertTrue(os.path.exists(result["pdf_path"]))
        self.assertNotIn("error", result)

    def test_pdf_missing_market_weather_data(self):
        """Test PDF generation when downstream agents failed and return empty data."""
        incomplete_plan = self.valid_plan.copy()
        incomplete_plan["raw_agent_outputs"] = {"detection": {}} # No market or weather dict
        incomplete_plan["climate_advisory"] = None # Missing fields
        
        result = generate_report(self.session_id, incomplete_plan)
        
        self.assertTrue(os.path.exists(result["pdf_path"]))

if __name__ == '__main__':
    unittest.main()