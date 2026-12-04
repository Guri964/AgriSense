import unittest
from unittest.mock import patch, MagicMock
from agents.pest_agent import PestDetectionAgent

class TestPestDetectionAgent(unittest.TestCase):

    @patch('agents.pest_agent.PlantDiseaseModel')
    @patch('agents.pest_agent.GradCAM')
    @patch('torch.load')
    def setUp(self, mock_torch_load, mock_gradcam, mock_model):
        """Mocks the heavy PyTorch loading for rapid unit testing."""
        self.agent = PestDetectionAgent(model_path="dummy.pth", class_map_path="dummy_classes.json")
        self.agent.classes = ["Apple___Apple_scab", "Wheat___Yellow_Rust", "Tomato___healthy"]

    def test_risk_mapping_critical(self):
        risk, action = self.agent._map_risk_level(0.92)
        self.assertEqual(risk, "Critical")
        self.assertIn("Immediate treatment", action)

    def test_risk_mapping_moderate(self):
        risk, action = self.agent._map_risk_level(0.55)
        self.assertEqual(risk, "Moderate")
        self.assertIn("Monitor closely", action)

    def test_risk_mapping_low(self):
        risk, action = self.agent._map_risk_level(0.30)
        self.assertEqual(risk, "Low / Uncertain")
        self.assertIn("clearer image", action)

    @patch('agents.pest_agent.Image.open')
    @patch('agents.pest_agent.apply_heatmap')
    def test_process_success(self, mock_apply_heatmap, mock_image_open):
        # Mocking the inference loop
        mock_image_open.return_value.convert.return_value = MagicMock()
        self.agent.grad_cam.generate.return_value = (MagicMock(), 1) # Class 1: Wheat___Yellow_Rust
        
        mock_outputs = MagicMock()
        mock_outputs.dim = 2
        
        with patch('torch.nn.functional.softmax') as mock_softmax:
            mock_softmax.return_value = [[0.05, 0.90, 0.05]]
            
            result = self.agent.process("test_leaf.jpg")
            
            self.assertEqual(result["disease_class"], "Wheat___Yellow_Rust")
            self.assertEqual(result["confidence_score"], 0.9)
            self.assertEqual(result["risk_level"], "Critical")
            self.assertTrue(result["heatmap_path"].endswith("_heatmap.jpg"))

    def test_process_file_not_found(self):
        result = self.agent.process("nonexistent_image.jpg")
        self.assertEqual(result["disease_class"], "Unknown / No Image Provided")
        self.assertIn("error", result)

if __name__ == '__main__':
    unittest.main()